/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ************************************************************************/

// HIP + Verbs mixed data-path tests (single-process / loopback group):
//   * vat_vmm_dmabuf_reg_not_regmr   — VMM buffers must register via dmabuf only
//   * vat_gpu_read_flush_after_recv  — GDR read-flush ordering (MUST-PASS)
//   * vat_gpu_mr_dereg_inflight      — MR teardown under RDMA load
//   * vat_reg_free_mem__*            — NIC registration must not lower free
//                                      device memory (alloc x reg cases)
//
// The data-path tests use a loopback RC QP (self-connect) so a single process
// issues RDMA to its own GPU memory. The GPU-NIC coherence test (2-rank) lives in
// verbs/hip_coherence.cc; the alloc x reg matrix in verbs/hip_alloc_matrix.cc.
//
// Built only with BOTH HIP and ibverbs (see CMake). Without either, empty TU.

#if defined(ACCEPT_HAVE_HIP) && defined(ACCEPT_HAVE_IBVERBS)

#include "verbs/GdrMem.hpp"
#include "verbs/RcConn.hpp"
#include "verbs/VerbsPerf.hpp"

#include <unistd.h>  // close

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "common/Perf.hpp"
#include "common/TestRegistry.hpp"
#include "hip/utils/HipHelpers.hpp"
#include "hip/utils/HipTest.hpp"

namespace acceptance {

namespace {

constexpr size_t kMsgSize = 4096;
constexpr uint8_t kSeed = 0xA5;
constexpr int kPollTimeoutMs = 5000;

// Fill `buf` with the seeded byte pattern the RDMA verify step checks against.
void fill_seed_pattern(uint8_t* buf, size_t n) {
  for (size_t i = 0; i < n; ++i)
    buf[i] = static_cast<uint8_t>(kSeed + i);
}

// Allocate a device VMM buffer into the shared VmmMapping RAII owner (which
// unmaps/frees/releases on scope exit). Returns "" on success; a reason
// otherwise (VMM may be unsupported -> skip).
std::string vmm_alloc(VmmMapping& mapping, size_t req_size) {
  int dev = 0;
  hipError_t e = hipGetDevice(&dev);
  if (e != hipSuccess)
    return std::string("hipGetDevice: ") + hipGetErrorString(e);

  hipMemGenericAllocationHandle_t handle = 0;
  size_t size = 0;
  std::string create_err = vmm_create_pinned(req_size, dev, &handle, &size);
  if (!create_err.empty()) return create_err;

  // On failure the mapping owns `handle` (own_handle=true) and releases it on
  // scope exit, so no manual hipMemRelease here.
  return mapping.map(handle, size, dev, /*own_handle=*/true);
}

// Bring up a loopback RC QP (self-connect). Returns "" on success; sets skip=true
// when the failure is skip-worthy (no device / no active port).
std::string loopback_conn(verbsx::RcConn& conn, bool& skip_it) {
  skip_it = false;
  bool no_dev = false;
  std::string err = conn.open("", no_dev);
  if (!err.empty()) { skip_it = no_dev; return err; }
  err = conn.to_rts(conn.local());
  if (!err.empty()) return "loopback QP bring-up: " + err;
  return "";
}

// Build a RemoteBuf targeting `addr` with `rkey`.
verbsx::RemoteBuf remote_buf(void* addr, uint32_t rkey) {
  verbsx::RemoteBuf rb;
  rb.addr = reinterpret_cast<uint64_t>(addr);
  rb.rkey = rkey;
  return rb;
}

// Seed-fill a caller-owned host staging buffer and register it LOCAL_WRITE on
// `pd`. Returns the MR (nullptr on failure); `buf` must outlive the MR.
struct ibv_mr* register_staging_src(struct ibv_pd* pd,
                                    std::vector<uint8_t>& buf) {
  fill_seed_pattern(buf.data(), buf.size());
  return ibv_reg_mr(pd, buf.data(), buf.size(), IBV_ACCESS_LOCAL_WRITE);
}

// Post one signaled RDMA write of `payload_bytes` and reap its completion.
// Used by the functional teardown-stress loop, which needs distinct wr_ids.
std::string write_and_poll(verbsx::RcConn& connection, uint32_t local_key,
                           void* local_addr, size_t payload_bytes,
                           const verbsx::RemoteBuf& remote, uint64_t wr_id) {
  std::string reason = connection.post_write(
      local_key, local_addr, static_cast<uint32_t>(payload_bytes), remote,
      wr_id);
  if (reason.empty()) {
    reason = connection.poll(kPollTimeoutMs, nullptr);
  }
  return reason;
}

}  // namespace

// Confirms the RCCL rule that VMM/cuMem buffers must be registered with the NIC
// via dmabuf, NOT ibv_reg_mr: ibv_reg_mr on a VMM buffer must fail cleanly, the
// VMM state must survive that failure, and ibv_reg_dmabuf_mr + RDMA_WRITE must
// then succeed on the same buffer.
ACCEPT_TEST(vat_vmm_dmabuf_reg_not_regmr, "verbs/hip_mixed", Topology::Single,
            Kind::Functional, 30) {
  (void)ctx;
  verbsx::RcConn conn;
  bool skip_it = false;
  std::string err = loopback_conn(conn, skip_it);
  if (!err.empty()) return skip_it ? skip(err) : fail(err);

  VmmMapping vmm;
  const std::string alloc_err = vmm_alloc(vmm, kMsgSize);
  if (!alloc_err.empty()) return skip("VMM unavailable: " + alloc_err);

  // (1) ibv_reg_mr MUST fail on a VMM buffer (expected: Bad address / EFAULT).
  struct ibv_mr* bad =
      ibv_reg_mr(conn.pd(), vmm.get(), vmm.size(), verbsx::kRdmaAccessFlags);
  if (bad != nullptr) {
    ibvw::safe_dereg_mr(bad);
    return fail("ibv_reg_mr unexpectedly succeeded on a VMM buffer "
                "(RCCL requires dmabuf-only registration)");
  }

  // (2) VMM state must remain valid after the failed registration.
  hipError_t memset_err = hipMemset(vmm.get(), 0, vmm.size());
  if (memset_err != hipSuccess)
    return fail(std::string("VMM state corrupted after failed ibv_reg_mr "
                            "(hipMemset: ") +
                hipGetErrorString(memset_err) + ")");
  (void)hipDeviceSynchronize();

  // (3) dmabuf export + ibv_reg_dmabuf_mr MUST succeed. VMM VA ranges export via
  // hipMemGetHandleForAddressRange; the fd covers the range from vmm.get(), so
  // the MR offset is 0.
  int fd = -1;
  hipError_t export_err = hipMemGetHandleForAddressRange(
      &fd, reinterpret_cast<hipDeviceptr_t>(vmm.get()), vmm.size(),
      hipMemRangeHandleTypeDmaBufFd, 0);
  if (export_err != hipSuccess || fd < 0)
    return skip(std::string("VMM dmabuf export unsupported "
                            "(hipMemGetHandleForAddressRange: ") +
                hipGetErrorString(export_err) + ")");
  struct ibv_mr* mr = ibv_reg_dmabuf_mr(
      conn.pd(), 0, vmm.size(), reinterpret_cast<uint64_t>(vmm.get()), fd,
      verbsx::kRdmaAccessFlags);
  if (mr == nullptr) {
    ::close(fd);
    return fail(ibvw::errno_reason("ibv_reg_dmabuf_mr failed on VMM buffer"));
  }

  // (4) loopback RDMA_WRITE into the VMM buffer + verify.
  std::vector<uint8_t> staging(kMsgSize);
  struct ibv_mr* staging_mr = register_staging_src(conn.pd(), staging);

  PerfSink perf;
  std::string reason;
  bool ok = false;
  if (staging_mr == nullptr) {
    reason = "ibv_reg_mr(staging src) failed";
  } else {
    verbsx::RemoteBuf remote = remote_buf(vmm.get(), mr->rkey);
    reason = perf_rdma(perf, "vmm.dmabuf.write", conn, RdmaOp::Write,
                       staging_mr->lkey, staging.data(), kMsgSize, remote,
                       kPollTimeoutMs);
    if (reason.empty()) {
      std::string verify_err;
      ok = verbsx::verify_pattern(vmm.get(), kMsgSize, kSeed, &verify_err);
      if (!ok) reason = verify_err;
    }
  }

  ibvw::safe_dereg_mr(staging_mr);
  ibvw::safe_dereg_mr(mr);
  ::close(fd);

  if (!ok) return fail(reason.empty() ? "RDMA_WRITE verify failed" : reason);

  return pass_with_perf(std::move(perf));
}

// GDR read-flush ordering: after an RDMA_WRITE into a GPU dmabuf buffer, a
// loopback RDMA_READ on a SEPARATE flush QP (own PD) must complete before the
// buffer is read back, and the full payload must then be visible (no stale data).
ACCEPT_TEST(vat_gpu_read_flush_after_recv, "verbs/hip_mixed", Topology::Single,
            Kind::Functional, 30) {
  (void)ctx;
  verbsx::RcConn wconn;   // write QP
  verbsx::RcConn fconn;   // flush QP (separate PD)
  bool skip_it = false;
  std::string err = loopback_conn(wconn, skip_it);
  if (!err.empty()) return skip_it ? skip(err) : fail(err);
  err = loopback_conn(fconn, skip_it);
  if (!err.empty()) return skip_it ? skip(err) : fail(err);

  // GPU (fine-grained) target buffer, zeroed.
  std::string aerr;
  void* gpu = verbsx::alloc(verbsx::Alloc::FineGrain, kMsgSize, &aerr);
  if (gpu == nullptr) return skip("GPU alloc unsupported: " + aerr);
  HIP_CHECK(hipMemset(gpu, 0, kMsgSize));
  HIP_CHECK(hipDeviceSynchronize());

  std::string rerr;
  verbsx::Registration wmr = verbsx::reg(
      wconn.pd(), gpu, kMsgSize, verbsx::kRdmaAccessFlags, verbsx::Reg::DmabufV1,
      &rerr);
  if (wmr.mr == nullptr) {
    verbsx::free_(verbsx::Alloc::FineGrain, gpu);
    return skip("GPU dmabuf MR (write PD) unsupported: " + rerr);
  }
  verbsx::Registration fmr = verbsx::reg(
      fconn.pd(), gpu, kMsgSize, verbsx::kRdmaAccessFlags, verbsx::Reg::DmabufV1,
      &rerr);
  if (fmr.mr == nullptr) {
    verbsx::dereg(wmr);
    verbsx::free_(verbsx::Alloc::FineGrain, gpu);
    return skip("GPU dmabuf MR (flush PD) unsupported: " + rerr);
  }

  // Host staging source (pattern) for the write, and a flush sink for the read.
  std::vector<uint8_t> staging(kMsgSize);
  struct ibv_mr* staging_mr = register_staging_src(wconn.pd(), staging);
  std::vector<uint8_t> flush_sink(kMsgSize, 0);
  struct ibv_mr* flush_mr =
      ibv_reg_mr(fconn.pd(), flush_sink.data(), kMsgSize, IBV_ACCESS_LOCAL_WRITE);

  PerfSink perf;
  std::string reason;
  bool ok = false;
  if (staging_mr == nullptr || flush_mr == nullptr) {
    reason = "ibv_reg_mr(staging) failed";
  } else {
    verbsx::RemoteBuf write_target = remote_buf(gpu, wmr.mr->rkey);
    reason = perf_rdma(perf, "gdr.write", wconn, RdmaOp::Write, staging_mr->lkey,
                       staging.data(), kMsgSize, write_target, kPollTimeoutMs);

    if (reason.empty()) {
      // Read-flush: RDMA_READ the just-written GPU bytes over the flush QP.
      verbsx::RemoteBuf flush_target = remote_buf(gpu, fmr.mr->rkey);
      reason = perf_rdma(perf, "gdr.read_flush", fconn, RdmaOp::Read,
                         flush_mr->lkey, flush_sink.data(), kMsgSize,
                         flush_target, kPollTimeoutMs);
    }
    if (reason.empty()) {
      std::string verify_err;
      ok = verbsx::verify_pattern(gpu, kMsgSize, kSeed, &verify_err);
      if (!ok) reason = "stale GPU data after read-flush: " + verify_err;
    }
  }

  ibvw::safe_dereg_mr(staging_mr);
  ibvw::safe_dereg_mr(flush_mr);
  verbsx::dereg(fmr);
  verbsx::dereg(wmr);
  verbsx::free_(verbsx::Alloc::FineGrain, gpu);

  if (!ok) return fail(reason.empty() ? "read-flush verify failed" : reason);

  return pass_with_perf(std::move(perf));
}

// MR lifecycle / teardown under load: repeatedly allocate a GPU buffer, register
// it as a dmabuf MR, drive RDMA_WRITE traffic, then deregister and free in the
// correct order. Catches use-after-free / VMM corruption / teardown-ordering
// bugs (the isolated child + Runner watchdog catch a hang or crash).
ACCEPT_TEST(vat_gpu_mr_dereg_inflight, "verbs/hip_mixed", Topology::Single,
            Kind::Functional, 60) {
  (void)ctx;
  verbsx::RcConn conn;
  bool skip_it = false;
  std::string err = loopback_conn(conn, skip_it);
  if (!err.empty()) return skip_it ? skip(err) : fail(err);

  // Persistent host staging source.
  std::vector<uint8_t> src(kMsgSize);
  struct ibv_mr* smr = register_staging_src(conn.pd(), src);
  if (smr == nullptr) return fail("ibv_reg_mr(staging src) failed");

  constexpr int kIters = 100;
  std::string reason;
  bool skipped = false;

  // Perf: time each iteration's RDMA write in place (perf mode only) so the metric
  // comes from the real teardown-under-load loop, not a separate synthetic pass.
  std::vector<double> write_samples_us;
  for (int it = 0; it < kIters; ++it) {
    std::string aerr;
    void* gpu = verbsx::alloc(verbsx::Alloc::DeviceMalloc, kMsgSize, &aerr);
    if (gpu == nullptr) { reason = "GPU alloc failed: " + aerr; break; }

    std::string rerr;
    verbsx::Registration r = verbsx::reg(
        conn.pd(), gpu, kMsgSize, verbsx::kRdmaAccessFlags, verbsx::Reg::DmabufV1,
        &rerr);
    if (r.mr == nullptr) {
      verbsx::free_(verbsx::Alloc::DeviceMalloc, gpu);
      if (it == 0) { skipped = true; reason = "GPU dmabuf MR unsupported: " + rerr; }
      else reason = "GPU dmabuf MR failed mid-run: " + rerr;
      break;
    }

    verbsx::RemoteBuf rb = remote_buf(gpu, r.mr->rkey);
    const PerfClock::time_point write_start = PerfClock::now();
    reason = write_and_poll(conn, smr->lkey, src.data(), kMsgSize, rb,
                            static_cast<uint64_t>(it) + 1);
    if (reason.empty() && perf_probe_mode()) {
      write_samples_us.push_back(
          std::chrono::duration<double, std::micro>(PerfClock::now() -
                                                    write_start)
              .count());
    }

    // Spot-check payload integrity on the first and last iteration (not every
    // one, to keep the teardown loop cheap) -- the completion alone does not
    // prove the bytes landed.
    if (reason.empty() && (it == 0 || it == kIters - 1)) {
      std::string verr;
      if (!verbsx::verify_pattern(gpu, kMsgSize, kSeed, &verr))
        reason = "payload mismatch: " + verr;
    }

    // Teardown ordering under load: dereg MR (+ close dmabuf) BEFORE freeing the
    // HIP allocation the MR was pinning.
    verbsx::dereg(r);
    verbsx::free_(verbsx::Alloc::DeviceMalloc, gpu);
    if (!reason.empty()) { reason = "iter " + std::to_string(it) + ": " + reason; break; }
  }

  ibvw::safe_dereg_mr(smr);
  if (skipped) return skip(reason);
  if (!reason.empty()) return fail(reason);

  PerfSink perf;
  emit_latency_samples(perf, "write_during_dereg.lat", std::move(write_samples_us));
  return pass_with_perf(std::move(perf));
}

// ---------------------------------------------------------------------------
// Free device memory across NIC registration
// ---------------------------------------------------------------------------
//
// Registering GPU memory with the NIC pins memory that is already allocated, so
// it must not lower the free device memory hipMemGetInfo reports, which is what
// allocations are admitted against. Each case allocates 1/8 of the GPU,
// registers it twice (deregistering and closing the DMA-BUF in between), and
// samples used memory after every step, both as HIP reports it and as amdgpu's
// sysfs mem_info_vram_used. When registration is charged, a hipMalloc that fits
// in physically free VRAM but not in the reported free memory tells a lost
// capacity from a misreported one. hipMemGetInfo is device-wide, so the GPU must
// not be used by another process meanwhile. The perf map carries every delta
// (GiB) on pass and fail.

namespace {

constexpr long long kGiB = 1LL << 30;
constexpr long long kChargeToleranceBytes = 256LL << 20;
constexpr long long kProbeMarginBytes = 2 * kGiB;
constexpr int kUsedSamples = 3;
constexpr int kUsedSampleGapMs = 100;
// Memory freed by a previous process, or by hipFree, leaves mem_info_vram_used
// up to seconds after hipMemGetInfo, in one step. The cap keeps two settles well
// inside the test timeout where the two views never agree.
constexpr long long kSettledGapBytes = kGiB;
constexpr int kSettleGapMs = 250;
constexpr int kSettleMaxMs = 20000;

enum class AccountingAlloc { Device, FineGrain, Vmm };

const char* accounting_alloc_name(AccountingAlloc alloc) {
  switch (alloc) {
    case AccountingAlloc::Device:    return "hipMalloc";
    case AccountingAlloc::FineGrain: return "hipExtMalloc(FineGrain)";
    default:                         return "VMM";
  }
}

std::string format_gib(long long bytes) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.2f", static_cast<double>(bytes) / kGiB);
  return text;
}

struct Usage {
  long long total = 0;
  long long hip = 0;    // total - free, as hipMemGetInfo reports it
  long long vram = -1;  // amdgpu sysfs mem_info_vram_used; -1 when unreadable
};

long long get_vram_used(int dev) {
  char bus_id[64] = {};
  if (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), dev) != hipSuccess) return -1;
  std::string path = bus_id;
  for (char& c : path) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  std::ifstream in("/sys/bus/pci/devices/" + path + "/mem_info_vram_used");
  long long bytes = -1;
  if (!(in >> bytes)) return -1;
  return bytes;
}

std::string sample_usage(int dev, Usage* usage) {
  hipError_t status = hipDeviceSynchronize();
  if (status != hipSuccess)
    return std::string("hipDeviceSynchronize: ") + hipGetErrorString(status);
  std::vector<long long> used;
  for (int sample = 0; sample < kUsedSamples; ++sample) {
    if (sample > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(kUsedSampleGapMs));
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    status = hipMemGetInfo(&free_bytes, &total_bytes);
    if (status != hipSuccess)
      return std::string("hipMemGetInfo: ") + hipGetErrorString(status);
    usage->total = static_cast<long long>(total_bytes);
    used.push_back(static_cast<long long>(total_bytes - free_bytes));
  }
  const auto middle = used.begin() + kUsedSamples / 2;
  std::nth_element(used.begin(), middle, used.end());
  usage->hip = *middle;
  usage->vram = get_vram_used(dev);
  return "";
}

// With nothing registered, both views of used memory agree once frees have landed.
std::string sample_settled_usage(int dev, Usage* usage) {
  std::string err = sample_usage(dev, usage);
  for (int waited = 0; err.empty() && usage->vram >= 0 && waited < kSettleMaxMs;
       waited += kSettleGapMs) {
    if (std::llabs(usage->vram - usage->hip) <= kSettledGapBytes) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(kSettleGapMs));
    err = sample_usage(dev, usage);
  }
  return err;
}

// Whether `bytes` more can be allocated right now; the probe is freed at once.
bool try_hip_malloc(long long bytes) {
  void* extra = nullptr;
  if (hipMalloc(&extra, static_cast<size_t>(bytes)) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  (void)hipFree(extra);
  return true;
}

// The buffer under test, freed explicitly so that the step can be sampled.
class AccountingBuffer {
 public:
  explicit AccountingBuffer(AccountingAlloc alloc) : alloc_(alloc) {}
  ~AccountingBuffer() { release(); }
  AccountingBuffer(const AccountingBuffer&) = delete;
  AccountingBuffer& operator=(const AccountingBuffer&) = delete;

  // Returns "" on success; `unsupported` marks a reason worth a skip.
  std::string allocate(size_t size, bool& unsupported) {
    unsupported = false;
    if (alloc_ == AccountingAlloc::Vmm) {
      std::string err = vmm_alloc(vmm_, size);
      if (!err.empty()) { unsupported = true; return "VMM unavailable: " + err; }
      ptr_ = vmm_.get();
    } else {
      std::string err;
      ptr_ = verbsx::alloc(mode(), size, &err);
      if (ptr_ == nullptr) return err;
    }
    hipError_t status = hipMemset(ptr_, 0, size);
    if (status != hipSuccess) return std::string("hipMemset: ") + hipGetErrorString(status);
    return "";
  }

  void release() {
    if (ptr_ == nullptr) return;
    if (alloc_ == AccountingAlloc::Vmm) vmm_.reset();
    else verbsx::free_(mode(), ptr_);
    ptr_ = nullptr;
  }

  void* get() const { return ptr_; }

 private:
  verbsx::Alloc mode() const {
    return alloc_ == AccountingAlloc::Device ? verbsx::Alloc::DeviceMalloc
                                             : verbsx::Alloc::FineGrain;
  }

  AccountingAlloc alloc_;
  VmmMapping vmm_;
  void* ptr_ = nullptr;
};

// One registration, with the export, the MR and the DMA-BUF fd as separate steps.
class AccountingRegistration {
 public:
  AccountingRegistration(AccountingAlloc alloc, verbsx::Reg reg, struct ibv_pd* pd,
                         void* ptr, size_t size)
      : alloc_(alloc), reg_(reg), pd_(pd), ptr_(ptr), size_(size) {}
  ~AccountingRegistration() { deregister(); close_fd(); }
  AccountingRegistration(const AccountingRegistration&) = delete;
  AccountingRegistration& operator=(const AccountingRegistration&) = delete;

  std::string export_fd() {
    if (reg_ == verbsx::Reg::Std) return "";
    if (alloc_ == AccountingAlloc::Vmm) {
      hipError_t status = hipMemGetHandleForAddressRange(
          &fd_, reinterpret_cast<hipDeviceptr_t>(ptr_), size_,
          hipMemRangeHandleTypeDmaBufFd, 0);
      if (status != hipSuccess || fd_ < 0) {
        fd_ = -1;
        return std::string("hipMemGetHandleForAddressRange: ") + hipGetErrorString(status);
      }
      return "";
    }
    const hsa_status_t status =
        reg_ == verbsx::Reg::DmabufV1
            ? hsa_amd_portable_export_dmabuf(ptr_, size_, &fd_, &offset_)
            : hsa_amd_portable_export_dmabuf_v2(ptr_, size_, &fd_, &offset_,
                                                HSA_AMD_DMABUF_MAPPING_TYPE_PCIE);
    if (status != HSA_STATUS_SUCCESS) {
      fd_ = -1;
      return std::string(verbsx::reg_name(reg_)) + ": export failed (hsa_status=" +
             std::to_string(static_cast<int>(status)) + ")";
    }
    return "";
  }

  std::string register_mr() {
    const int access = static_cast<int>(verbsx::kRdmaAccessFlags);
    if (reg_ == verbsx::Reg::Std) {
      mr_ = ibv_reg_mr(pd_, ptr_, size_, access);
      return mr_ ? "" : ibvw::errno_reason("ibv_reg_mr failed");
    }
    mr_ = ibv_reg_dmabuf_mr(pd_, offset_, size_, reinterpret_cast<uint64_t>(ptr_),
                            fd_, access);
    return mr_ ? "" : ibvw::errno_reason("ibv_reg_dmabuf_mr failed");
  }

  void deregister() {
    if (mr_ != nullptr) ibvw::safe_dereg_mr(mr_);
    mr_ = nullptr;
  }

  void close_fd() {
    if (fd_ < 0) return;
    if (alloc_ == AccountingAlloc::Vmm) ::close(fd_);
    else hsa_amd_portable_close_dmabuf(fd_);
    fd_ = -1;
  }

 private:
  AccountingAlloc alloc_;
  verbsx::Reg reg_;
  struct ibv_pd* pd_;
  void* ptr_;
  size_t size_;
  struct ibv_mr* mr_ = nullptr;
  int fd_ = -1;
  uint64_t offset_ = 0;
};

TestResult reg_free_mem_case(AccountingAlloc alloc, verbsx::Reg reg) {
  const int dev = topology::get_rank_gpu();
  HIP_CHECK(hipSetDevice(dev));

  verbsx::RcConn conn;
  bool no_device = false;
  std::string err = conn.open("", no_device);
  if (!err.empty()) return no_device ? skip(err) : fail(err);

  Usage start;
  err = sample_settled_usage(dev, &start);
  if (!err.empty()) return fail(err);
  const long long size = std::max(kGiB, start.total / 8 / kGiB * kGiB);

  AccountingBuffer buffer(alloc);
  bool unsupported = false;
  err = buffer.allocate(static_cast<size_t>(size), unsupported);
  if (!err.empty()) return unsupported ? skip(err) : fail(err);

  Usage allocated, exported, registered, deregistered, closed, registered2, freed;
  if (!(err = sample_settled_usage(dev, &allocated)).empty()) return fail(err);

  std::string probe = "not tried";
  {
    AccountingRegistration first(alloc, reg, conn.pd(), buffer.get(),
                                 static_cast<size_t>(size));
    if (!(err = first.export_fd()).empty()) return skip("DMA-BUF export unsupported: " + err);
    if (!(err = sample_usage(dev, &exported)).empty()) return fail(err);
    if (!(err = first.register_mr()).empty()) {
      if (reg == verbsx::Reg::Std)
        return skip(std::string("ibv_reg_mr on ") + accounting_alloc_name(alloc) +
                    " memory is unsupported (no peer-memory client?): " + err);
      return fail(err);
    }
    if (!(err = sample_usage(dev, &registered)).empty()) return fail(err);

    // The same probe before registering rules out a limit on one large allocation.
    const long long charge = registered.hip - exported.hip;
    if (charge > kChargeToleranceBytes && registered.vram >= 0) {
      const long long reported_free = registered.total - registered.hip;
      const long long physical_free = registered.total - registered.vram;
      const long long probe_bytes = reported_free + charge / 2;
      if (probe_bytes + kProbeMarginBytes <= physical_free) {
        first.deregister();
        const bool before = try_hip_malloc(probe_bytes);
        if (!(err = first.register_mr()).empty()) return fail("re-registration: " + err);
        const bool after = try_hip_malloc(probe_bytes);
        probe = format_gib(probe_bytes) + " GiB hipMalloc " +
                (before ? "succeeded" : "was refused") + " before registering and " +
                (after ? "succeeded" : "was refused") + " while registered";
      }
    }

    first.deregister();
    if (!(err = sample_usage(dev, &deregistered)).empty()) return fail(err);
    first.close_fd();
    if (!(err = sample_usage(dev, &closed)).empty()) return fail(err);
  }
  {
    AccountingRegistration second(alloc, reg, conn.pd(), buffer.get(),
                                  static_cast<size_t>(size));
    if (!(err = second.export_fd()).empty()) return fail("second export: " + err);
    if (!(err = second.register_mr()).empty()) return fail("second registration: " + err);
    if (!(err = sample_usage(dev, &registered2)).empty()) return fail(err);
  }
  buffer.release();
  if (!(err = sample_usage(dev, &freed)).empty()) return fail(err);

  const long long export_charge = exported.hip - allocated.hip;
  const long long reg_charge = registered.hip - exported.hip;
  const long long vram_moved =
      registered.vram >= 0 && exported.vram >= 0 ? registered.vram - exported.vram : 0;
  const long long after_dereg = deregistered.hip - allocated.hip;
  const long long after_close = closed.hip - allocated.hip;
  const long long reg2_charge = registered2.hip - closed.hip;
  const long long after_free = freed.hip - start.hip;

  PerfSink perf;
  auto emit_gib = [&perf](const char* metric, long long bytes) {
    emit_value(perf, metric, static_cast<double>(bytes) / kGiB, "GiB");
  };
  emit_gib("reg_free_mem.size", size);
  emit_gib("reg_free_mem.export", export_charge);
  emit_gib("reg_free_mem.register", reg_charge);
  emit_gib("reg_free_mem.vram_at_register", vram_moved);
  emit_gib("reg_free_mem.after_dereg", after_dereg);
  emit_gib("reg_free_mem.after_close", after_close);
  emit_gib("reg_free_mem.register2", reg2_charge);
  emit_gib("reg_free_mem.after_free", after_free);

  // after_free is reported, not judged: VMM memory outlives its release below
  // ROCm 7.13 with no NIC involved (ROCM-20991, Vmm_Reclaim_Cycles_*).
  const bool charged = export_charge > kChargeToleranceBytes ||
                       reg_charge > kChargeToleranceBytes ||
                       reg2_charge > kChargeToleranceBytes;
  if (!charged) return pass_with_perf(std::move(perf));

  TestResult result = fail(
      std::string("registering ") + format_gib(size) + " GiB of " +
      accounting_alloc_name(alloc) + " memory took " + format_gib(reg_charge) +
      " GiB of free device memory (export " + format_gib(export_charge) +
      ") while vram_used moved " +
      (registered.vram >= 0 ? format_gib(vram_moved) : std::string("n/a")) +
      "; still taken after dereg " + format_gib(after_dereg) +
      ", after fd close " + format_gib(after_close) + "; a second registration took " +
      format_gib(reg2_charge) + " more; physically fitting probe: " + probe +
      "; " + format_gib(after_free) + " GiB not returned after free");
  result.perf = std::move(perf);
  return result;
}

}  // namespace

// Ids read vat_reg_free_mem__<alloc>__<registration>; VMM exports through
// hipMemGetHandleForAddressRange, as RCCL's cuMem path does.
#define VAT_REG_FREE_MEM(SUF, A, R)                                               \
  ACCEPT_TEST(vat_reg_free_mem__##SUF, "verbs/hip_mixed", Topology::Single,       \
              Kind::Functional, 120) {                                            \
    (void)ctx;                                                                    \
    return reg_free_mem_case(AccountingAlloc::A, verbsx::Reg::R);                 \
  }

VAT_REG_FREE_MEM(device__regmr,             Device,    Std)
VAT_REG_FREE_MEM(device__dmabuf_v1,         Device,    DmabufV1)
VAT_REG_FREE_MEM(device__dmabuf_v2_pcie,    Device,    DmabufV2Pcie)
VAT_REG_FREE_MEM(finegrain__dmabuf_v1,      FineGrain, DmabufV1)
VAT_REG_FREE_MEM(finegrain__dmabuf_v2_pcie, FineGrain, DmabufV2Pcie)
VAT_REG_FREE_MEM(vmm__dmabuf,               Vmm,       DmabufV1)

}  // namespace acceptance

#endif  // ACCEPT_HAVE_HIP && ACCEPT_HAVE_IBVERBS
