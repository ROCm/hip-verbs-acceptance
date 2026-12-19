/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ************************************************************************/

// Verbs acceptance test -- unidirectional RDMA_WRITE message rate
// (vat_write_msg_rate), REAL 2-node.
//
// What this measures. The client (rank 1) streams 8-byte RDMA_WRITEs over one RC
// QP to the server (rank 0), which is passive, and the test reports messages per
// second. At 8 B the wire and the NIC's DMA engines are nowhere near their limit,
// so the rate is set by how fast the CPU can build and ring WQEs: 1 / rate is the
// per-message cost of ibv_post_send plus the amortized CQ reap. A send queue that
// lives in a slow-to-write memory (e.g. an uncached controller memory buffer on
// ionic, where every post costs ~3 us of MMIO stores against ~0.15-0.5 us for a
// host-memory or write-combining queue) shows up directly as a lower rate. Timing
// the whole loop, rather than individual posts, also captures the stall that an
// uncached store defers to the next call.
//
// Two modes run on the same QP, one after the other:
//   noinline -- the 8 B payload is gathered from a registered MR (SGE with lkey);
//   inline   -- IBV_SEND_INLINE: the payload rides in the WQE, no lkey, no DMA read
//               of the source. Skipped (with a note) when the provider does not
//               grant max_inline_data >= 8.
//
// Message pattern (perftest-style window): at most kWindow WRs outstanding, every
// kSignalEvery-th WR signaled, the CQ reaped in batches when the window is full.
// A timed pass is one burst of kMsgs messages including draining the last
// completion. Message g carries g+1 into remote slot g % kSlots; after the burst
// the server checks each slot holds the value of the last message that targeted
// it. The no-inline source ring has kSlots entries (> the window), so a source
// slot is never rewritten while its WR is still in flight.
//
// Metric (--kind perf only, report-only -- perf never gates):
//   write_msg_rate.{noinline,inline}.<stat>.8B   unit Mmsg/s (higher is better)
// The per-message cost in ns is 1000 / rate.
//
// Built only with ACCEPT_WITH_IBVERBS (ACCEPT_HAVE_IBVERBS).

#ifdef ACCEPT_HAVE_IBVERBS

#include "verbs/RcConn.hpp"
#include "verbs/TwoNode.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/Bootstrap.hpp"
#include "common/Perf.hpp"
#include "common/TestRegistry.hpp"

namespace acceptance {

namespace {

constexpr int kClientRank = 1;  // initiator; server (target) = !is_client

constexpr uint32_t kPayload = sizeof(uint64_t);  // 8 B per message
constexpr int kSlots = 1024;                     // 8 B slots in the target window
constexpr int kMsgs = 1 << 16;                   // messages per timed pass
constexpr int kTxDepth = 128;                    // send queue depth requested
constexpr int kSignalEvery = 16;                 // every Nth WR is signaled
// Outstanding-WR cap. Unsignaled WRs retire only with the next signaled CQE, so
// leave one signaling batch of headroom below the queue depth: a provider that
// keeps a slot free (or rounds the depth down) never sees a full queue.
constexpr int kWindow = kTxDepth - kSignalEvery;
constexpr int kReapBatch = 32;
constexpr std::chrono::milliseconds kStallBudget{5000};  // max time with no CQE

static_assert(kMsgs % kSlots == 0, "slot check assumes whole slot cycles");
static_assert(kMsgs % kSignalEvery == 0, "the burst must end on a signaled WR");
static_assert(kWindow >= kSignalEvery, "window must hold one signaling batch");
static_assert(kSlots > kTxDepth, "source slots must outlive in-flight WRs");

struct Mode {
  const char* name;
  bool        inline_payload;
};
constexpr Mode kModes[] = {{"noinline", false}, {"inline", true}};

// Wait for at least one completion (and retire it), failing when none arrives
// within kStallBudget. The deadline is per wait, not per run, so a long but
// progressing run on a slow host never trips it.
std::string reap_progress(verbsx::RcConn& conn, int& inflight) {
  struct ibv_wc wc[kReapBatch];
  const auto deadline = PerfClock::now() + kStallBudget;
  for (;;) {
    int n = 0;
    if (std::string e = conn.reap(wc, kReapBatch, &n); !e.empty()) return e;
    if (n > 0) {
      inflight -= n * kSignalEvery;
      return "";
    }
    if (PerfClock::now() > deadline)
      return "no send completion for " + std::to_string(kStallBudget.count()) +
             " ms (" + std::to_string(inflight) + " WRs outstanding)";
  }
}

// One burst of kMsgs RDMA_WRITEs; returns when every completion is back. `seq` is
// the running message counter (it keeps counting across passes of one mode).
std::string write_burst(verbsx::RcConn& conn, uint32_t lkey, uint64_t* ring,
                        const verbsx::RemoteBuf& remote, bool inline_payload,
                        uint64_t& seq) {
  struct ibv_sge sge;
  std::memset(&sge, 0, sizeof(sge));
  sge.length = kPayload;
  sge.lkey = inline_payload ? 0u : lkey;  // inline: no source MR involved

  struct ibv_send_wr wr;
  std::memset(&wr, 0, sizeof(wr));
  wr.wr_id = 1;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.wr.rdma.rkey = remote.rkey;
  const int base_flags = inline_payload ? IBV_SEND_INLINE : 0;

  int inflight = 0;
  for (int i = 0; i < kMsgs; ++i) {
    while (inflight >= kWindow) {
      if (std::string e = reap_progress(conn, inflight); !e.empty()) return e;
    }

    const uint64_t slot = seq % kSlots;
    ring[slot] = seq + 1;
    sge.addr = reinterpret_cast<uint64_t>(&ring[slot]);
    wr.wr.rdma.remote_addr = remote.addr + slot * kPayload;
    wr.send_flags =
        base_flags | (((i + 1) % kSignalEvery == 0) ? IBV_SEND_SIGNALED : 0);
    if (std::string e = conn.post_chain(&wr); !e.empty()) return e;
    ++inflight;
    ++seq;
  }

  while (inflight > 0) {
    if (std::string e = reap_progress(conn, inflight); !e.empty()) return e;
  }
  return "";
}

// Server side: after `total` messages, slot s must hold the value of the last
// message that targeted it, total - kSlots + s + 1 (total is a whole number of
// slot cycles). Returns "" or the first mismatch.
std::string verify_slots(const uint64_t* window, uint64_t total) {
  for (int s = 0; s < kSlots; ++s) {
    const uint64_t want = total - kSlots + s + 1;
    if (window[s] != want)
      return "slot " + std::to_string(s) + " holds " + std::to_string(window[s]) +
             ", expected " + std::to_string(want) + " after " +
             std::to_string(total) + " messages";
  }
  return "";
}

}  // namespace

// Unidirectional 8 B RDMA_WRITE message rate, noinline and inline.
ACCEPT_TEST(vat_write_msg_rate, "verbs/datapath", Topology::TwoNode,
            Kind::Functional, 120) {
  if (ctx.size != 2 || ctx.boot == nullptr) return skip("needs 2 ranks");
  Bootstrap* boot = ctx.boot;
  const bool is_client = (ctx.rank == kClientRank);

  // Ask for inline room, but do not skip the whole test when it is not granted:
  // the noinline mode still runs.
  verbsx::RcConn conn;
  bool skip_it = false;
  std::string e = verbsx::connect_peer(ctx, conn, &skip_it, kPayload, kTxDepth,
                                       /*require_inline=*/false);
  if (!e.empty()) return skip_it ? skip(e) : fail(e);

  const bool inline_ok = verbsx::gate(boot, conn.max_inline() >= kPayload
                                                ? verbsx::G_OK
                                                : verbsx::G_SKIP) == verbsx::G_OK;
  if (!inline_ok && is_client)
    std::fprintf(stderr,
                 "[msg-rate] inline mode skipped: provider granted "
                 "max_inline_data=%u < %u on a rank\n",
                 conn.max_inline(), kPayload);

  std::vector<uint64_t> window(kSlots, 0);  // target window and client source ring
  verbsx::ScopedMr mr(conn, window.data(), window.size() * kPayload,
                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE, boot, ctx);
  if (!mr) return fail("ibv_reg_mr failed on a rank");

  std::string reason;
  PerfSink perf;
  for (const Mode& mode : kModes) {
    if (mode.inline_payload && !inline_ok) continue;

    if (!is_client) std::fill(window.begin(), window.end(), uint64_t{0});
    boot->barrier();  // server window is cleared before the client writes
    if (is_client) {
      // PerfLoop: one pass functional, warmup+N in perf mode. Each pass is one
      // burst of kMsgs messages; `seq` keeps counting so the server can predict
      // every slot's final value.
      uint64_t seq = 0;
      PerfLoop loop;
      for (auto pass : loop) {
        (void)pass;
        reason = write_burst(conn, mr.lkey(), window.data(), mr.peer_rb(),
                             mode.inline_payload, seq);
        if (!reason.empty()) break;
      }
      if (reason.empty())
        loop.emit_rate(perf, std::string("write_msg_rate.") + mode.name, kMsgs,
                       kPayload);
    }
    boot->barrier();  // every completion is back before the server reads
    if (!is_client) {
      const uint64_t total = static_cast<uint64_t>(PerfLoop().run_count()) * kMsgs;
      reason = verify_slots(window.data(), total);
      if (!reason.empty()) reason = std::string(mode.name) + ": " + reason;
    }
    if (verbsx::gate(boot, reason.empty() ? verbsx::G_OK : verbsx::G_FAIL) !=
        verbsx::G_OK) {
      if (reason.empty()) reason = std::string("peer failed in ") + mode.name;
      break;
    }
  }
  return verbsx::gate_return_perf(boot, reason, std::move(perf));
}

}  // namespace acceptance

#endif  // ACCEPT_HAVE_IBVERBS
