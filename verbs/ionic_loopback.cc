/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ************************************************************************/

// Verbs acceptance tests -- ionic same-NIC loopback under RCCL's IB-CAST CTS
// protocol (single node). Two device contexts on one ionic NIC stand in for two
// GPU partitions that share it, which RCCL connects over NET loopback when
// NCCL_P2P_DISABLE=1. Tests:
//   * vat_ionic_loopback_inline_cts -- every 32-byte inline RDMA WRITE CTS must
//                                      land intact while both loopback ends sit
//                                      on the same UDMA engine under 1 MiB data
//                                      traffic
// Built only with ACCEPT_HAVE_IBVERBS. Without it, an empty TU.

#ifdef ACCEPT_HAVE_IBVERBS

#include "verbs/RcConn.hpp"
#include "wrapper/verbs/IonicDvApi.hpp"
#include "wrapper/verbs/VerbsHelpers.hpp"

#include <arpa/inet.h>  // htonl

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/TestRegistry.hpp"

namespace acceptance {

namespace {

// The AICOMRCCL-4091 reproducer's configuration: RCCL's channel count, CTS
// FIFO depth and slot stride, send window and message size.
constexpr int kChannels = 64;
constexpr int kSlots = 32;
constexpr size_t kSlotStride = 512;
constexpr uint64_t kWindow = 8;
constexpr uint64_t kIters = 20;
constexpr size_t kDataBytes = 1 << 20;

// Each session recreates every QP, since the CTS loss shows in the first steps
// of a new connection.
constexpr int kSessions = 5;

// A data writer and a CTS writer per channel, in each of the two directions.
constexpr int kDirections = 2;
constexpr int kConns = 2 * kDirections * kChannels;

constexpr int kCqDepth = 1024;
constexpr int kDataSendDepth = 512;
constexpr int kCtsRecvDepth = 2 * kSlots;
constexpr int kPollBatch = 16;

constexpr uint8_t kPortNum = 1;
constexpr uint8_t kHopLimit = 255;
constexpr uint8_t kMinRnrTimer = 12;  // 0.64 ms
constexpr uint8_t kAckTimeout = 20;   // 4.096 us * 2^20, about 4.3 s
constexpr uint8_t kRetryCount = 7;
constexpr uint8_t kRnrRetry = 7;      // 7 = retry indefinitely
constexpr uint8_t kMaxRdAtomic = 1;

// Longer than one ACK timeout, so a packet the NIC retransmits after
// kAckTimeout is not reported as a stall.
constexpr auto kStall = std::chrono::seconds(10);

// IB-CAST CTS record. idx is the posted index + 1, so a zeroed slot never
// matches.
struct Cts {
  uint64_t addr;
  uint32_t rkey;
  int32_t size;
  uint8_t nreqs;
  uint8_t rx_req_index;
  uint16_t tag;
  uint32_t idx;
  uint8_t pad[8];
};
static_assert(sizeof(Cts) == 32, "the CTS must be one 32-byte inline WRITE");

// One device context, playing one GPU partition.
struct Side {
  struct ibv_context* ctx = nullptr;
  struct ibv_pd* pd = nullptr;
  std::vector<uint8_t> fifo;  // CTS slots this side's data writers poll
  std::vector<uint8_t> land;  // data from the peer; contents never checked
  std::vector<uint8_t> src;
  struct ibv_mr* fifo_mr = nullptr;
  struct ibv_mr* land_mr = nullptr;
  struct ibv_mr* src_mr = nullptr;

  Side() = default;
  Side(const Side&) = delete;
  Side& operator=(const Side&) = delete;
  ~Side() {
    ibvw::safe_dereg_mr(fifo_mr);
    ibvw::safe_dereg_mr(land_mr);
    ibvw::safe_dereg_mr(src_mr);
    ibvw::safe_dealloc_pd(pd);
    ibvw::safe_close_device(ctx);
  }
};

// One RC QP. A data writer (is_send) consumes CTS from self->fifo and writes
// data into peer->land; the CTS writer it is wired to lives on the peer side.
struct Conn {
  Side* self = nullptr;
  Side* peer = nullptr;
  bool is_send = false;
  int ch = 0;
  struct ibv_cq* cq = nullptr;
  struct ibv_qp* qp = nullptr;
  uint64_t head = 0;
  uint64_t done = 0;

  Conn() = default;
  Conn(const Conn&) = delete;
  Conn& operator=(const Conn&) = delete;
  ~Conn() {
    ibvw::safe_destroy_qp(qp);
    ibvw::safe_destroy_cq(cq);
  }
};

size_t slot_offset(int ch, uint64_t k) {
  return (static_cast<size_t>(ch) * kSlots + k % kSlots) * kSlotStride;
}

volatile Cts* cts_at(const Conn& c, uint64_t k) {
  return reinterpret_cast<volatile Cts*>(c.self->fifo.data() +
                                         slot_offset(c.ch, k));
}

// The k-th CTS on channel `ch`, granting a window slot of `owner`'s landing
// buffer.
Cts make_cts(const Side& owner, int ch, uint64_t k) {
  Cts cts;
  std::memset(&cts, 0, sizeof(cts));
  cts.addr = reinterpret_cast<uint64_t>(owner.land.data() +
                                        (k % kWindow) * kDataBytes);
  cts.rkey = owner.land_mr->rkey;
  cts.size = static_cast<int32_t>(kDataBytes);
  cts.nreqs = 1;
  cts.rx_req_index = static_cast<uint8_t>(k);
  cts.tag = static_cast<uint16_t>(ch);
  cts.idx = static_cast<uint32_t>(k + 1);
  return cts;
}

std::string conn_name(const Conn& c) {
  return std::string(c.is_send ? "data writer" : "CTS writer") + " ch " +
         std::to_string(c.ch);
}

struct ibv_context* open_context(const std::string& dev_name) {
  int n = 0;
  struct ibv_device** list = ibv_get_device_list(&n);
  struct ibv_context* ctx = nullptr;

  for (int i = 0; list != nullptr && i < n && ctx == nullptr; ++i)
    if (dev_name == ibv_get_device_name(list[i])) ctx = ibv_open_device(list[i]);

  ibvw::safe_free_device_list(list);
  return ctx;
}

std::string create_qp(Conn& c) {
  struct ibv_qp_init_attr a;
  std::memset(&a, 0, sizeof(a));
  a.send_cq = c.cq;
  a.recv_cq = c.cq;
  a.qp_type = IBV_QPT_RC;
  a.cap.max_send_wr = c.is_send ? kDataSendDepth : kSlots;
  a.cap.max_recv_wr = c.is_send ? 0 : kCtsRecvDepth;
  a.cap.max_send_sge = 1;
  a.cap.max_recv_sge = 1;
  a.cap.max_inline_data = sizeof(Cts);

  c.qp = ibv_create_qp(c.self->pd, &a);
  if (c.qp == nullptr)
    return conn_name(c) + ": ibv_create_qp failed: " + std::strerror(errno);

  if (!c.is_send && a.cap.max_inline_data < sizeof(Cts))
    return conn_name(c) + ": granted max_inline_data=" +
           std::to_string(a.cap.max_inline_data) + " < " +
           std::to_string(sizeof(Cts));
  return "";
}

// INIT -> RTR -> RTS against `remote_qpn` on the same NIC (own GID).
std::string connect_qp(struct ibv_qp* qp, uint32_t remote_qpn,
                       const union ibv_gid& gid, int sgid) {
  struct ibv_qp_attr a;
  std::memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = kPortNum;
  a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                IBV_QP_ACCESS_FLAGS))
    return "INIT failed: " + std::string(std::strerror(errno));

  struct ibv_port_attr pa;
  std::memset(&pa, 0, sizeof(pa));
  if (ibv_query_port(qp->context, kPortNum, &pa))
    return "ibv_query_port failed: " + std::string(std::strerror(errno));

  std::memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = pa.active_mtu;
  a.dest_qp_num = remote_qpn;
  a.rq_psn = 0;
  a.max_dest_rd_atomic = kMaxRdAtomic;
  a.min_rnr_timer = kMinRnrTimer;
  a.ah_attr.is_global = 1;
  a.ah_attr.grh.dgid = gid;
  a.ah_attr.grh.sgid_index = static_cast<uint8_t>(sgid);
  a.ah_attr.grh.hop_limit = kHopLimit;
  a.ah_attr.port_num = kPortNum;
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    return "RTR failed: " + std::string(std::strerror(errno));

  std::memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_RTS;
  a.timeout = kAckTimeout;
  a.retry_cnt = kRetryCount;
  a.rnr_retry = kRnrRetry;
  a.sq_psn = 0;
  a.max_rd_atomic = kMaxRdAtomic;
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                IBV_QP_MAX_QP_RD_ATOMIC))
    return "RTS failed: " + std::string(std::strerror(errno));
  return "";
}

std::string poll_conn(Conn& c, bool& progress) {
  struct ibv_wc wc[kPollBatch];
  const int n = ibv_poll_cq(c.cq, kPollBatch, wc);
  if (n < 0) return conn_name(c) + ": ibv_poll_cq failed";

  for (int i = 0; i < n; ++i) {
    if (wc[i].status != IBV_WC_SUCCESS)
      return conn_name(c) + ": completion error " +
             ibv_wc_status_str(wc[i].status) + " (vendor_err " +
             std::to_string(wc[i].vendor_err) + ")";

    if ((c.is_send && wc[i].opcode == IBV_WC_RDMA_WRITE) ||
        (!c.is_send && wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM)) {
      ++c.done;
      progress = true;
    }
  }
  return "";
}

std::string cts_progress(Conn& c, bool& progress) {
  while (c.head < kIters && c.head - c.done < kWindow) {
    struct ibv_recv_wr rwr;
    std::memset(&rwr, 0, sizeof(rwr));
    rwr.wr_id = c.head;
    struct ibv_recv_wr* bad_rwr = nullptr;
    if (ibv_post_recv(c.qp, &rwr, &bad_rwr))
      return conn_name(c) + ": ibv_post_recv failed: " + std::strerror(errno);

    const uint64_t slot = c.head % kSlots;
    Cts cts = make_cts(*c.self, c.ch, c.head);

    struct ibv_sge sge;
    sge.addr = reinterpret_cast<uint64_t>(&cts);
    sge.length = sizeof(cts);
    sge.lkey = 0;
    struct ibv_send_wr wr;
    std::memset(&wr, 0, sizeof(wr));
    wr.wr_id = slot;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_INLINE | (slot == 0 ? IBV_SEND_SIGNALED : 0);
    wr.wr.rdma.remote_addr = reinterpret_cast<uint64_t>(
        c.peer->fifo.data() + slot_offset(c.ch, c.head));
    wr.wr.rdma.rkey = c.peer->fifo_mr->rkey;

    struct ibv_send_wr* bad = nullptr;
    if (ibv_post_send(c.qp, &wr, &bad))
      return conn_name(c) + ": inline CTS post failed: " + std::strerror(errno);
    ++c.head;
    progress = true;
  }
  return poll_conn(c, progress);
}

std::string data_progress(Conn& c, bool& progress) {
  while (c.head < kIters && c.head - c.done < kWindow) {
    volatile Cts* cts = cts_at(c, c.head);
    if (cts->idx != static_cast<uint32_t>(c.head + 1)) break;
    std::atomic_thread_fence(std::memory_order_acquire);

    const Cts want = make_cts(*c.peer, c.ch, c.head);
    const bool intact = cts->addr == want.addr && cts->rkey == want.rkey &&
                        cts->size == want.size && cts->nreqs == want.nreqs &&
                        cts->rx_req_index == want.rx_req_index &&
                        cts->tag == want.tag;
    if (!intact)
      return conn_name(c) + ": CTS idx " + std::to_string(want.idx) +
             " in slot " + std::to_string(c.head % kSlots) +
             " landed with wrong contents";

    struct ibv_sge sge;
    sge.addr = reinterpret_cast<uint64_t>(c.self->src.data());
    sge.length = static_cast<uint32_t>(want.size);
    sge.lkey = c.self->src_mr->lkey;
    struct ibv_send_wr wr;
    std::memset(&wr, 0, sizeof(wr));
    wr.wr_id = c.head;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data = htonl(static_cast<uint32_t>(c.head));
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = want.addr;
    wr.wr.rdma.rkey = want.rkey;

    struct ibv_send_wr* bad = nullptr;
    if (ibv_post_send(c.qp, &wr, &bad))
      return conn_name(c) + ": data post failed: " + std::strerror(errno);
    ++c.head;
    progress = true;
  }
  return poll_conn(c, progress);
}

std::string describe_stall(const std::vector<Conn>& conns) {
  for (const Conn& c : conns) {
    const bool waits_for_cts =
        c.is_send && c.head < kIters && c.head - c.done < kWindow;
    if (!waits_for_cts) continue;

    const uint32_t want = static_cast<uint32_t>(c.head + 1);
    const uint32_t have = cts_at(c, c.head)->idx;
    int later = 0;
    for (uint64_t k = c.head + 1; k < c.head + kSlots; ++k)
      if (cts_at(c, k)->idx == static_cast<uint32_t>(k + 1)) ++later;

    return conn_name(c) + " waits for CTS idx " + std::to_string(want) +
           " in slot " + std::to_string(c.head % kSlots) + ", slot holds " +
           std::to_string(have) + ", " + std::to_string(later) +
           " later CTS landed" +
           (have != want && later > 0 ? " (inline RDMA WRITE lost)" : "");
  }

  for (const Conn& c : conns) {
    if (c.done >= kIters) continue;
    return conn_name(c) + " waits for completions: " +
           std::to_string(c.head) + " posted, " + std::to_string(c.done) +
           " completed";
  }
  return "no unfinished connection";
}

std::string run_session(std::vector<Conn>& conns) {
  auto last_progress = std::chrono::steady_clock::now();
  for (;;) {
    bool progress = false;
    bool all_done = true;
    for (Conn& c : conns) {
      const std::string reason =
          c.is_send ? data_progress(c, progress) : cts_progress(c, progress);
      if (!reason.empty()) return reason;
      if (c.done < kIters) all_done = false;
    }
    if (all_done) return "";

    const auto now = std::chrono::steady_clock::now();
    if (progress)
      last_progress = now;
    else if (now - last_progress > kStall)
      return "no progress for " + std::to_string(kStall.count()) +
             " s: " + describe_stall(conns);
  }
}

}  // namespace

// ionic same-NIC loopback inline CTS (single-node, AICOMRCCL-4091). Two
// contexts on one ionic device, both PDs on the low UDMA engine, run the
// IB-CAST CTS FIFO protocol with 1 MiB WRITE_WITH_IMM data: 64 channels each
// way, 5 sessions of fresh QPs. FAIL on a CTS with wrong contents or on a
// 10 s stall, naming the CTS slot that never landed. SKIP without libionic; NA
// on non-ionic via policy.
ACCEPT_TEST(vat_ionic_loopback_inline_cts, "verbs/datapath", Topology::Single,
            Kind::Functional, 120) {
  (void)ctx;
  if (!ionicdv::init())
    return skip("libionic direct-verbs unavailable (ionic_dv_pd_set_udma_mask "
                "not resolvable via dlvsym @ IONIC_1.0)");

  verbsx::RcConn base;  // device and GID resolution only
  bool no_dev = false;
  std::string e = base.open("", no_dev);
  if (!e.empty()) return no_dev ? skip(e) : fail(e);
  const int sgid = base.gid_index();
  if (sgid < 0)
    return skip("no routable RoCEv2 GID index for " + base.dev_name());
  union ibv_gid gid;
  std::memcpy(gid.raw, base.local().gid, sizeof(gid.raw));

  Side sides[kDirections];
  for (Side& s : sides) {
    s.ctx = open_context(base.dev_name());
    if (s.ctx == nullptr)
      return fail("ibv_open_device(" + base.dev_name() + ") failed: " +
                  std::strerror(errno));

    s.pd = ibv_alloc_pd(s.ctx);
    if (s.pd == nullptr) return fail("ibv_alloc_pd failed");
    const int rc = ionicdv::pd_set_udma_mask()(s.pd, ionicdv::kUdmaLow);
    if (rc != 0)
      return fail("ionic_dv_pd_set_udma_mask(LOW) rc=" + std::to_string(rc) +
                  ": " + std::strerror(std::abs(rc)));

    s.fifo.assign(static_cast<size_t>(kChannels) * kSlots * kSlotStride, 0);
    s.land.assign(kWindow * kDataBytes, 0);
    s.src.assign(kDataBytes, 0);
    const int remote = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    s.fifo_mr = ibv_reg_mr(s.pd, s.fifo.data(), s.fifo.size(), remote);
    s.land_mr = ibv_reg_mr(s.pd, s.land.data(), s.land.size(), remote);
    s.src_mr = ibv_reg_mr(s.pd, s.src.data(), s.src.size(),
                          IBV_ACCESS_LOCAL_WRITE);
    if (s.fifo_mr == nullptr || s.land_mr == nullptr || s.src_mr == nullptr)
      return fail(std::string("ibv_reg_mr failed: ") + std::strerror(errno));
  }

  // conns[2i] is a data writer, conns[2i+1] the CTS writer wired to it.
  // Declared after `sides` so QPs and CQs are destroyed before their PDs.
  std::vector<Conn> conns(kConns);
  for (int dir = 0; dir < kDirections; ++dir) {
    for (int ch = 0; ch < kChannels; ++ch) {
      Conn& snd = conns[2 * (dir * kChannels + ch)];
      Conn& rcv = conns[2 * (dir * kChannels + ch) + 1];
      snd.self = &sides[dir];
      snd.peer = &sides[1 - dir];
      snd.is_send = true;
      snd.ch = ch;
      rcv.self = &sides[1 - dir];
      rcv.peer = &sides[dir];
      rcv.ch = ch;
    }
  }

  for (Conn& c : conns) {
    c.cq = ibv_create_cq(c.self->ctx, kCqDepth, nullptr, nullptr, 0);
    if (c.cq == nullptr) return fail("ibv_create_cq failed");
  }

  for (int session = 0; session < kSessions; ++session) {
    const std::string at = "session " + std::to_string(session) + ": ";
    for (Side& s : sides) std::memset(s.fifo.data(), 0, s.fifo.size());

    for (Conn& c : conns) {
      c.head = 0;
      c.done = 0;
      e = create_qp(c);
      if (!e.empty()) return fail(at + e);
    }

    for (size_t i = 0; i < conns.size(); i += 2) {
      Conn& snd = conns[i];
      Conn& rcv = conns[i + 1];
      e = connect_qp(snd.qp, rcv.qp->qp_num, gid, sgid);
      if (e.empty()) e = connect_qp(rcv.qp, snd.qp->qp_num, gid, sgid);
      if (!e.empty()) return fail(at + conn_name(snd) + " pair: " + e);
    }

    e = run_session(conns);
    for (Conn& c : conns) {
      ibvw::safe_destroy_qp(c.qp);
      c.qp = nullptr;
    }
    if (!e.empty()) return fail(at + e);
  }
  return pass();
}

}  // namespace acceptance

#endif  // ACCEPT_HAVE_IBVERBS
