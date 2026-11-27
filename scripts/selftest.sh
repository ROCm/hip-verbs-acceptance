#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

# selftest.sh — end-to-end self-test of the acceptance harness against the
# synthetic oracle ("Synthetic validation matrix").
#
# This is the Step-4 validation deliverable. It drives the real `hva`
# binary over the synthetic vendor and asserts, via python3 parsing of
# report.json, that the full gate matrix, the synth fields, discovery mode, the
# explicit-missing-policy hard error, and the --filter masking fix all behave.
#
# Usage:  selftest.sh [path-to-hva-binary] [path-to-source-dir]
#   binary default:     ./build/hva
#   source-dir default: .                (so policy/synthetic.csv is found)
#
# Exits non-zero if ANY check fails. No `set -e` (the full gate run is EXPECTED
# to exit 1 — we capture that code explicitly rather than aborting on it).

set -u

# ---------------------------------------------------------------------------
# Arg + path resolution (make everything absolute so cwd changes are safe).
# ---------------------------------------------------------------------------
abspath() {
  # Resolve a path to absolute without requiring it to exist as a dir we cd into.
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *)  printf '%s/%s\n' "$(pwd)" "$1" ;;
  esac
}

BIN_ARG="${1:-./build/hva}"
SRC_ARG="${2:-.}"

BIN="$(abspath "$BIN_ARG")"
SRC="$(cd "$SRC_ARG" 2>/dev/null && pwd)"
if [ -z "${SRC:-}" ]; then
  printf 'selftest: source dir not found: %s\n' "$SRC_ARG" >&2
  exit 2
fi
# --policy now names a DIRECTORY containing per-vendor CSVs (policy/<vendor>.csv).
POLICY="$SRC/policy"

if [ ! -x "$BIN" ]; then
  printf 'selftest: hva binary not found or not executable: %s\n' "$BIN" >&2
  exit 2
fi
if [ ! -f "$POLICY/synthetic.csv" ]; then
  printf 'selftest: policy/synthetic.csv not found at: %s\n' "$POLICY/synthetic.csv" >&2
  exit 2
fi

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  printf 'selftest: python3 not found (set PYTHON=...)\n' >&2
  exit 2
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hva_selftest.XXXXXX")"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

CHECKS=0
FAILURES=0

pass() { CHECKS=$((CHECKS + 1)); printf 'PASS: %s\n' "$1"; }
fail() {
  CHECKS=$((CHECKS + 1))
  FAILURES=$((FAILURES + 1))
  printf 'FAIL: %s\n' "$1"
  if [ -n "${2:-}" ]; then
    printf '      %s\n' "$2"
  fi
}

# Run the binary with args, capturing exit code into RC and output into a log.
# Never aborts the script on non-zero exit (we assert on RC explicitly).
RC=0
run_bin() {
  local log="$1"; shift
  "$BIN" "$@" >"$log" 2>&1
  RC=$?
  return 0
}

# ---------------------------------------------------------------------------
# The oracle table (full unfiltered gate run). Each line:
#   id class status gate_fail flagged
# ---------------------------------------------------------------------------
ORACLE="$TMP/oracle.txt"
cat >"$ORACLE" <<'EOF'
syn_pass must_pass pass false false
syn_fail must_pass fail true false
syn_skip must_pass fail true false
syn_crash_abort must_pass fail true false
syn_crash_segv must_pass fail true false
syn_hang must_pass fail true false
syn_hang_ignore_sigterm must_pass fail true false
syn_exit_nonzero must_pass fail true false
syn_corrupt_result must_pass fail true false
syn_spawn_grandchild_hang must_pass fail true false
syn_known_failure_fail known_failure fail true false
syn_known_failure_pass known_failure fail true false
syn_na na na false false
EOF
# syn_unclassified is intentionally absent from synthetic.csv -> not run.

# Expected summary counts (known_failure outputs as fail).
EXP_PASS=1; EXP_FAIL=11; EXP_SKIP=0; EXP_NA=1; EXP_KB=0; EXP_UNC=0

# ===========================================================================
# Check (a): full gate matrix.
# ===========================================================================
REP_A="$TMP/rep_full.json"
LOG_A="$TMP/full.log"
run_bin "$LOG_A" --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_A"
RC_A=$RC

if [ "$RC_A" -eq 1 ]; then
  pass "full gate run exits 1 (expected gate fail)"
else
  fail "full gate run exit code" "expected 1, got $RC_A"
  cat "$LOG_A"
fi

if [ ! -f "$REP_A" ]; then
  fail "full gate report.json written" "missing: $REP_A"
  cat "$LOG_A"
else
  # Hand the report + oracle to python3 for structural assertions.
  "$PY" - "$REP_A" "$ORACLE" "$EXP_PASS" "$EXP_FAIL" "$EXP_SKIP" "$EXP_NA" \
      "$EXP_KB" "$EXP_UNC" <<'PYEOF' >"$TMP/a_out.txt" 2>&1
import json, sys
rep_path, oracle_path = sys.argv[1], sys.argv[2]
exp = list(map(int, sys.argv[3:9]))  # pass fail skip na kb unc
errs = []
with open(rep_path) as f:
    rep = json.load(f)

if rep.get("mode") != "gate":
    errs.append('mode != "gate": %r' % rep.get("mode"))
if rep.get("filtered") is not False:
    errs.append('filtered != false: %r' % rep.get("filtered"))

s = rep.get("summary", {})
got = [s.get("passed"), s.get("failed"), s.get("skipped"), s.get("not_applicable")]
names = ["passed", "failed", "skipped", "not_applicable"]
exp_counts = exp[:4]  # pass fail skip na (known_failure/unclassified gone)
for n, g, e in zip(names, got, exp_counts):
    if g != e:
        errs.append("summary.%s = %r, expected %d" % (n, g, e))

tests = {t["id"]: t for t in rep.get("tests", [])}
oracle_ids = set()
with open(oracle_path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        tid, cls, status, gate, flag = line.split()
        oracle_ids.add(tid)
        if tid not in tests:
            errs.append("missing test row: %s" % tid)
            continue
        t = tests[tid]
        if t.get("class") != cls:
            errs.append("%s class=%r expected %s" % (tid, t.get("class"), cls))
        if t.get("status") != status:
            errs.append("%s status=%r expected %s" % (tid, t.get("status"), status))
        if t.get("gate_fail") != (gate == "true"):
            errs.append("%s gate_fail=%r expected %s" % (tid, t.get("gate_fail"), gate))
        if t.get("flagged") != (flag == "true"):
            errs.append("%s flagged=%r expected %s" % (tid, t.get("flagged"), flag))

# Every report row must be in the oracle (no extras).
extra = set(tests) - oracle_ids
if extra:
    errs.append("unexpected test rows: %s" % sorted(extra))

# A runtime failure must keep its own reason in the JSON artifact (must_pass has
# no policy reason, so the field would be null if the runtime reason were dropped).
sf = tests.get("syn_fail")
if sf is not None and not sf.get("reason"):
    errs.append("syn_fail.reason is empty/null (runtime fail reason dropped)")

# Single-node report still emits a nodes[] entry (rank 0).
nodes = rep.get("nodes", [])
if not nodes or nodes[0].get("rank") != 0:
    errs.append("nodes[] missing rank 0: %r" % nodes)

if errs:
    print("\n".join(errs))
    sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "full gate matrix matches oracle (mode/filtered/summary/all rows)"
  else
    fail "full gate matrix matches oracle" "$(cat "$TMP/a_out.txt")"
  fi
fi

# ===========================================================================
# Check (b): synth fields (crash/timeout/corrupt) on the report from (a).
# ===========================================================================
if [ -f "$REP_A" ]; then
  "$PY" - "$REP_A" <<'PYEOF' >"$TMP/b_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
tests = {t["id"]: t for t in rep.get("tests", [])}
want = {
    "syn_crash_abort": "crash",
    "syn_crash_segv": "crash",
    "syn_exit_nonzero": "crash",
    "syn_hang": "timeout",
    "syn_hang_ignore_sigterm": "timeout",
    "syn_corrupt_result": "corrupt",
}
errs = []
for tid, exp in want.items():
    t = tests.get(tid)
    if t is None:
        errs.append("missing %s" % tid)
        continue
    got = t.get("synth")
    if got != exp:
        errs.append("%s synth=%r expected %s" % (tid, got, exp))
if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "synth fields correct (crash/timeout/corrupt)"
  else
    fail "synth fields correct" "$(cat "$TMP/b_out.txt")"
  fi
else
  fail "synth fields correct" "no report from check (a)"
fi

# ===========================================================================
# Check (c): no policy file -> WARN on stderr, exit 1 (gate active,
# all tests run as MUST_PASS; crash/hang tests gate-fail), report written.
# ===========================================================================
DISCO_DIR="$TMP/disco"   # a dir whose ./policy/ lacks synthetic.csv
mkdir -p "$DISCO_DIR/policy"   # policy dir present but no <vendor>.csv
REP_C="$TMP/rep_disco.json"
LOG_C="$TMP/disco.log"
# Run from a dir whose ./policy/ lacks synthetic.csv and do NOT pass --policy.
( cd "$DISCO_DIR" && "$BIN" --vendor synthetic --report "$REP_C" >"$LOG_C" 2>&1 )
RC_C=$?

if [ "$RC_C" -eq 1 ] && [ -f "$REP_C" ]; then
  # Verify WARN was printed to stderr and mode is "discovery".
  "$PY" - "$REP_C" "$LOG_C" <<'PYEOF' >"$TMP/c_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
with open(sys.argv[2]) as f:
    log = f.read()
errs = []
if rep.get("mode") != "discovery":
    errs.append('mode != "discovery": %r' % rep.get("mode"))
if "WARN:" not in log and "no policy file found" not in log:
    errs.append("no WARN message in output (WARN expected when no policy)")
if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "discovery mode (exit 1, WARN printed, mode=discovery, gate active)"
  else
    fail "discovery mode" "$(cat "$TMP/c_out.txt")"
  fi
else
  fail "discovery mode" "exit=$RC_C report_exists=$( [ -f "$REP_C" ] && echo yes || echo no )"
  cat "$LOG_C"
fi

# ===========================================================================
# Check (d): explicit missing policy -> nonzero exit, no report written.
# ===========================================================================
REP_D="$TMP/rep_missing.json"
LOG_D="$TMP/missing.log"
rm -f "$REP_D"
run_bin "$LOG_D" --vendor synthetic --policy /no/such/policy_file.csv --report "$REP_D"
RC_D=$RC
if [ "$RC_D" -ne 0 ] && [ ! -f "$REP_D" ]; then
  pass "explicit missing policy (nonzero exit, no report)"
else
  fail "explicit missing policy" \
       "exit=$RC_D report_exists=$( [ -f "$REP_D" ] && echo yes || echo no )"
  cat "$LOG_D"
fi

# ===========================================================================
# Check (e): --filter masking fix. Filter to syn_pass only -> report contains
# ONLY syn_pass, filtered==true, syn_fail ABSENT (not present as na), and the run
# does NOT gate-fail purely from omission.
# ===========================================================================
REP_E="$TMP/rep_filter.json"
LOG_E="$TMP/filter.log"
run_bin "$LOG_E" --filter syn_pass --vendor synthetic --policy "$POLICY/synthetic.csv" \
        --report "$REP_E"
RC_E=$RC

if [ ! -f "$REP_E" ]; then
  fail "filter masking fix" "no report written: $REP_E"
  cat "$LOG_E"
else
  "$PY" - "$REP_E" "$RC_E" <<'PYEOF' >"$TMP/e_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
rc = int(sys.argv[2])
errs = []
ids = [t["id"] for t in rep.get("tests", [])]
if ids != ["syn_pass"]:
    errs.append("tests[] ids = %r, expected exactly ['syn_pass']" % ids)
if rep.get("filtered") is not True:
    errs.append('filtered != true: %r' % rep.get("filtered"))
if any(t["id"] == "syn_fail" for t in rep.get("tests", [])):
    errs.append("syn_fail present in filtered report (masking bug)")
# syn_pass passes, so the filtered run must NOT gate-fail (exit 0). The point of
# the fix: omission of failing tests must not be the thing that flips the gate.
if rc != 0:
    errs.append("filtered run gate-failed (exit %d); syn_pass-only should pass" % rc)
if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "filter masking fix (only syn_pass, filtered=true, syn_fail absent, no spurious gate fail)"
  else
    fail "filter masking fix" "$(cat "$TMP/e_out.txt")"
    cat "$LOG_E"
  fi
fi

# ===========================================================================
# Check (f): 2-rank smoke (Step 5). Spawn two local worker processes that
# rendezvous over TCP on localhost, run the TwoNode syn2_* tests in-process with
# the shared SocketBootstrap, and reconcile the per-rank results into one report.
# Asserts:
#   * syn2_barrier -> pass (proves real cross-process barrier+exchange);
#   * syn2_r0fail_r1pass -> fail, gate_fail true, reduced_from {0:fail,1:pass};
#   * syn2_r0pass_r1passive -> pass, reduced_from {0:pass,1:none};
#   * overall gate FAIL (exit 1) because syn2_r0fail_r1pass fails.
# ===========================================================================
REP_F="$TMP/rep2.json"
LOG_F="$TMP/twonode.log"
# 'syn2_[!h]*' excludes syn2_hang: that test is ACCEPT_SYN_HANG-gated (check
# (q) below exercises it on its own, with the env var set) and would
# otherwise show up here as an unrelated MUST_PASS/skip gate-fail row since
# ACCEPT_SYN_HANG is not set in this invocation.
run_bin "$LOG_F" -n 2 --filter 'syn2_[!h]*' --vendor synthetic \
        --policy "$POLICY/synthetic.csv" --report "$REP_F"
RC_F=$RC

if [ ! -f "$REP_F" ]; then
  fail "2-rank smoke" "no report written: $REP_F"
  cat "$LOG_F"
else
  "$PY" - "$REP_F" "$RC_F" <<'PYEOF' >"$TMP/f_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
rc = int(sys.argv[2])
errs = []
tests = {t["id"]: t for t in rep.get("tests", [])}

def need(tid):
    t = tests.get(tid)
    if t is None:
        errs.append("missing test row: %s" % tid)
    return t

t = need("syn2_barrier")
if t is not None:
    if t.get("status") != "pass":
        errs.append("syn2_barrier status=%r expected pass "
                    "(cross-process exchange failed)" % t.get("status"))
    rf = t.get("reduced_from", {})
    if rf.get("0") != "pass" or rf.get("1") != "pass":
        errs.append("syn2_barrier reduced_from=%r expected {0:pass,1:pass}" % rf)

t = need("syn2_r0fail_r1pass")
if t is not None:
    if t.get("status") != "fail":
        errs.append("syn2_r0fail_r1pass status=%r expected fail" % t.get("status"))
    if t.get("gate_fail") is not True:
        errs.append("syn2_r0fail_r1pass gate_fail=%r expected true" % t.get("gate_fail"))
    rf = t.get("reduced_from", {})
    if rf.get("0") != "fail" or rf.get("1") != "pass":
        errs.append("syn2_r0fail_r1pass reduced_from=%r expected {0:fail,1:pass}" % rf)

t = need("syn2_r0pass_r1passive")
if t is not None:
    if t.get("status") != "pass":
        errs.append("syn2_r0pass_r1passive status=%r expected pass "
                    "(none is reduction identity)" % t.get("status"))
    rf = t.get("reduced_from", {})
    if rf.get("0") != "pass" or rf.get("1") != "none":
        errs.append("syn2_r0pass_r1passive reduced_from=%r expected {0:pass,1:none}" % rf)

if rc != 1:
    errs.append("2-rank gate exit=%d expected 1 (syn2_r0fail_r1pass fails)" % rc)

# nodes[] must reflect BOTH ranks, not a single hard-coded localhost/rank-0 entry.
ranks = sorted(n.get("rank") for n in rep.get("nodes", []))
if ranks != [0, 1]:
    errs.append("nodes[] ranks=%r expected [0, 1]" % ranks)

# launch{} records the -n / -ppn / -hosts shape: both ranks on localhost.
launch = rep.get("launch")
if launch != {"np": 2, "ppn": 2, "hosts": ["localhost"]}:
    errs.append("launch=%r expected {np:2, ppn:2, hosts:[localhost]}" % launch)

if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "2-rank smoke (SocketBootstrap barrier+exchange, reconciliation, reduced_from, gate FAIL exit 1)"
  else
    fail "2-rank smoke" "$(cat "$TMP/f_out.txt")"
    cat "$LOG_F"
  fi
fi

# ===========================================================================
# Check (g): launcher bounded-failure regression (CI-runnable, no second host).
# An unreachable node list must fail FAST with exit 4 (deploy/launch failure, not
# a gate verdict) and write NO report. The `.invalid` TLD guarantees an immediate
# NXDOMAIN, so this never blocks on a real network timeout. We still wrap the run
# in `timeout` and fail the check if it trips (proves "does not hang").
# ===========================================================================
REP_G="$TMP/rep_unreach.json"
LOG_G="$TMP/unreach.log"
rm -f "$REP_G"
# Hard wall: 30s. With .invalid the resolve fails instantly; --launch-timeout is
# a belt-and-suspenders bound on the overall ssh deadline.
timeout 30 "$BIN" -n 2 -hosts nosuchhost1.invalid,nosuchhost2.invalid \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_G" \
    --launch-timeout 20 >"$LOG_G" 2>&1
RC_G=$?

if [ "$RC_G" -eq 124 ]; then
  fail "launcher bounded-unreachable" \
       "run HUNG (timeout tripped at 30s); expected fast exit 4"
  cat "$LOG_G"
elif [ "$RC_G" -eq 4 ] && [ ! -f "$REP_G" ]; then
  pass "launcher bounded-unreachable (exit 4, fast, no report.json)"
else
  fail "launcher bounded-unreachable" \
       "exit=$RC_G (expected 4) report_exists=$( [ -f "$REP_G" ] && echo yes || echo no )"
  cat "$LOG_G"
fi

# ===========================================================================
# Check (h): process-GROUP kill reaches a grandchild (Runner setpgid + killpg).
# Run a focused isolated worker over just syn_spawn_grandchild_hang with
# ACCEPT_GC_PIDFILE set. The test forks a grandchild that records its OWN pid in
# that file and hangs; the test then hangs too. The Runner's watchdog must
# SIGTERM->SIGKILL the WHOLE group, killing the grandchild as well. Assert:
#   * the test row is fail / synth=timeout (the crash/hang gate signal), AND
#   * the recorded grandchild pid is no longer alive (kill -0 fails) — proving
#     the group kill reached it (a bare kill(child_pid) would have leaked it).
# ===========================================================================
GC_PIDFILE="$TMP/gc.pid"
GC_OUT="$TMP/gc_results.kv"
LOG_H="$TMP/gc.log"
rm -f "$GC_PIDFILE" "$GC_OUT"
# Bound with `timeout` so a regression that leaves the worker hung fails the
# check instead of hanging the suite. The test timeout is 2s; give generous slack.
# --isolate all is REQUIRED: this is a single-test run (one --filter match), which
# would otherwise default to in-process ("none") and the hang would not be caught
# by the watchdog. We are specifically exercising the isolated group-kill path.
ACCEPT_GC_PIDFILE="$GC_PIDFILE" timeout 30 "$BIN" --worker --rank 0 --size 1 \
    --results-out "$GC_OUT" --filter syn_spawn_grandchild_hang --isolate all \
    --vendor synthetic --policy "$POLICY/synthetic.csv" >"$LOG_H" 2>&1
RC_H=$?

if [ "$RC_H" -eq 124 ]; then
  fail "grandchild group-kill" "worker HUNG (timeout tripped); group kill failed?"
  cat "$LOG_H"
elif [ ! -f "$GC_OUT" ]; then
  fail "grandchild group-kill" "no worker results file: $GC_OUT (exit=$RC_H)"
  cat "$LOG_H"
else
  # 1) The test row must be fail / synth=timeout.
  ROW_OK=1
  if ! grep -q '^id=syn_spawn_grandchild_hang$' "$GC_OUT"; then ROW_OK=0; fi
  if ! grep -q '^status=fail$' "$GC_OUT"; then ROW_OK=0; fi
  if ! grep -q '^synth=timeout$' "$GC_OUT"; then ROW_OK=0; fi

  # 2) The grandchild pid must be recorded and now DEAD. Poll briefly to let the
  #    SIGKILL'd grandchild be reaped by init.
  GC_PID=""
  if [ -f "$GC_PIDFILE" ]; then GC_PID="$(head -n1 "$GC_PIDFILE" | tr -dc '0-9')"; fi
  GC_DEAD=0
  if [ -n "$GC_PID" ]; then
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if kill -0 "$GC_PID" 2>/dev/null; then
        sleep 0.2
      else
        GC_DEAD=1
        break
      fi
    done
  fi

  if [ "$ROW_OK" -eq 1 ] && [ -n "$GC_PID" ] && [ "$GC_DEAD" -eq 1 ]; then
    pass "grandchild group-kill (row fail/timeout; grandchild pid $GC_PID is dead)"
  else
    fail "grandchild group-kill" \
         "row_ok=$ROW_OK gc_pid='$GC_PID' gc_dead=$GC_DEAD (still alive => leak)"
    echo "--- results ---"; cat "$GC_OUT"
    echo "--- log ---"; cat "$LOG_H"
    # Best-effort: don't leave a leaked grandchild running across the suite.
    [ -n "$GC_PID" ] && kill -9 "$GC_PID" 2>/dev/null
  fi
fi

# ===========================================================================
# Check (i): watchdog timeout exit_code accuracy. A timed-out test that HONORS
# SIGTERM in the grace window must record exit_code -15 (SIGTERM); one that
# ignores SIGTERM and is force-killed must record -9 (SIGKILL). Both stay
# synth=timeout. Guards against regressing to a hard-coded -SIGKILL for every
# timeout (which would erase the SIGTERM-vs-SIGKILL watchdog signal).
# ===========================================================================
TO_OUT="$TMP/timeout.kv"
LOG_I="$TMP/timeout.log"
rm -f "$TO_OUT"
timeout 30 "$BIN" --worker --rank 0 --size 1 --results-out "$TO_OUT" \
    --filter 'syn_hang*' --kind all --vendor synthetic --policy "$POLICY/synthetic.csv" \
    >"$LOG_I" 2>&1
RC_I=$?
ec_of() {  # exit_code for the @test block whose id == $1 (exact match)
  awk -v id="$1" '
    /^id=/        { cur = substr($0, 4) }
    /^exit_code=/ { if (cur == id) { print substr($0, 11); exit } }
  ' "$TO_OUT"
}
if [ "$RC_I" -eq 124 ] || [ ! -f "$TO_OUT" ]; then
  fail "timeout exit_code accuracy" "worker hung or no results (exit=$RC_I)"
  cat "$LOG_I"
else
  EC_TERM="$(ec_of syn_hang)"
  EC_KILL="$(ec_of syn_hang_ignore_sigterm)"
  if [ "$EC_TERM" = "-15" ] && [ "$EC_KILL" = "-9" ]; then
    pass "timeout exit_code accuracy (SIGTERM-honoring -> -15, force-killed -> -9)"
  else
    fail "timeout exit_code accuracy" \
         "syn_hang='$EC_TERM' (want -15), syn_hang_ignore_sigterm='$EC_KILL' (want -9)"
    cat "$TO_OUT"
  fi
fi

# ===========================================================================
# Check (j): HW/FW discovery + environment descriptor (M1a/M1b). With
# ACCEPT_FAKE_ENV=1 the probe returns a deterministic descriptor (no hardware
# needed); the workers inherit the env var across fork/execv. Run a 2-rank
# localhost launch and assert every nodes[].environment is the fake descriptor
# and the run is homogeneous.
# ===========================================================================
REP_J="$TMP/rep_env.json"
LOG_J="$TMP/env.log"
ACCEPT_FAKE_ENV=1 timeout 60 "$BIN" -n 2 --filter 'syn2_*' \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_J" >"$LOG_J" 2>&1
RC_J=$?

if [ "$RC_J" -eq 124 ]; then
  fail "environment descriptor (fake env)" "run HUNG (timeout tripped)"
  cat "$LOG_J"
elif [ ! -f "$REP_J" ]; then
  fail "environment descriptor (fake env)" "no report written: $REP_J"
  cat "$LOG_J"
else
  "$PY" - "$REP_J" <<'PYEOF' >"$TMP/j_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
errs = []
if rep.get("homogeneous") is not True:
    errs.append('homogeneous != true: %r' % rep.get("homogeneous"))
nodes = rep.get("nodes", [])
if len(nodes) != 2:
    errs.append("expected 2 nodes, got %d" % len(nodes))
for n in nodes:
    env = n.get("environment", {})
    if env.get("vendor") != "thor":
        errs.append("rank %r environment.vendor=%r expected 'thor'"
                    % (n.get("rank"), env.get("vendor")))
    if not env.get("rocm_version"):
        errs.append("rank %r environment.rocm_version empty/null"
                    % n.get("rank"))
    if env.get("gpu_count") != 8:
        errs.append("rank %r environment.gpu_count=%r expected 8"
                    % (n.get("rank"), env.get("gpu_count")))
    rdma = env.get("rdma_devices", [])
    if not rdma or rdma[0].get("device") != "bnxt_re0":
        errs.append("rank %r rdma_devices missing bnxt_re0: %r"
                    % (n.get("rank"), rdma))
    else:
        want_pci = {"vendor": "thor", "vendor_source": "pci", "pci_vendor": "0x14e4",
                    "pci_device": "0x1760", "pci_subsystem_device": "0x0000"}
        got_pci = {k: rdma[0].get(k) for k in want_pci}
        if got_pci != want_pci:
            errs.append("rank %r rdma_devices[0] PCI fields=%r expected %r"
                        % (n.get("rank"), got_pci, want_pci))
    if n.get("topology", {}).get("hca_vendor") != "thor":
        errs.append("rank %r topology.hca_vendor=%r expected 'thor'"
                    % (n.get("rank"), n.get("topology", {}).get("hca_vendor")))
pol = rep.get("policy", {})
if pol.get("selected_by") != "policy" or not (pol.get("path") or "").endswith("synthetic.csv"):
    errs.append("policy=%r expected selected_by policy, path .../synthetic.csv" % pol)
    # M1c: symbols map present with the fake-env hsa probe true.
    syms = env.get("symbols")
    if not isinstance(syms, dict):
        errs.append("rank %r environment.symbols missing/!dict: %r"
                    % (n.get("rank"), syms))
    elif syms.get("hsa_amd_portable_export_dmabuf") is not True:
        errs.append("rank %r symbols.hsa_amd_portable_export_dmabuf=%r expected true"
                    % (n.get("rank"), syms.get("hsa_amd_portable_export_dmabuf")))
    # M1c: gpu_model / driver_version match the fake-env seam exactly (a mere
    # non-empty check would pass on any string and miss serialization drift).
    if env.get("gpu_model") != "gfx-fake":
        errs.append("rank %r environment.gpu_model=%r expected 'gfx-fake'"
                    % (n.get("rank"), env.get("gpu_model")))
    if env.get("driver_version") != "0.0-fake":
        errs.append("rank %r environment.driver_version=%r expected '0.0-fake'"
                    % (n.get("rank"), env.get("driver_version")))
    if env.get("hip_version") != "0.0-fake":
        errs.append("rank %r environment.hip_version=%r expected '0.0-fake'"
                    % (n.get("rank"), env.get("hip_version")))
if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  J_PY_RC=$?
  if [ "$J_PY_RC" -eq 0 ] && grep -q 'ROCm release version unknown' "$LOG_J"; then
    echo "fake env printed the unknown-ROCm-version ERROR line" >"$TMP/j_out.txt"
    J_PY_RC=1
  fi
  if [ "$J_PY_RC" -eq 0 ]; then
    pass "environment descriptor (fake env: vendor=thor, rocm non-empty, gpu_count=8, symbols/gpu_model/driver_version/hip_version, homogeneous, no ROCm-version ERROR)"
  else
    fail "environment descriptor (fake env)" "$(cat "$TMP/j_out.txt")"
    cat "$LOG_J"
  fi
fi

# ===========================================================================
# Check (k): `when` predicate engine with ACCEPT_FAKE_ENV=1.
# Uses policy/synthetic_when.csv which has rows with `when` predicates
# calibrated to the deterministic fake env (rocm_version="0.0-fake",
# driver_version="0.0-fake", gpu_count=8, libionic absent,
# hsa_amd_portable_export_dmabuf present).
#
# Asserts per the synthetic_when.csv comments:
#   syn_pass  -> na  (rocm<0.1 fires: 0.0-fake < 0.1 is true)
#   syn_fail  -> na  (single-row MUST_PASS,rocm>=1.0 fails: 0.0 not >= 1.0; no catch-all -> NA)
#   syn_skip  -> na  (rocm<0.1 fires, piecewise first row)
#   syn_crash_abort -> na (multi-term: rocm<0.1 AND gpu>=8 both true)
#   syn_crash_segv  -> na (sym:hsa_amd_portable_export_dmabuf present in fake env)
#   syn_hang        -> na (!sym:libionic: libionic absent in fake env)
# Also checks that syn_pass.when_matched == "rocm<0.1".
# ===========================================================================
if [ ! -f "$POLICY/synthetic_when.csv" ]; then
  fail "when-predicate (fake env)" \
       "policy/synthetic_when.csv not found: $POLICY/synthetic_when.csv"
else
  REP_K="$TMP/rep_when.json"
  LOG_K="$TMP/when.log"
  ACCEPT_FAKE_ENV=1 timeout 60 "$BIN" --vendor synthetic_when \
      --policy "$POLICY/synthetic_when.csv" --report "$REP_K" >"$LOG_K" 2>&1
  RC_K=$?

  if [ "$RC_K" -eq 124 ]; then
    fail "when-predicate (fake env)" "run HUNG (timeout tripped)"
    cat "$LOG_K"
  elif [ ! -f "$REP_K" ]; then
    fail "when-predicate (fake env)" "no report written: $REP_K"
    cat "$LOG_K"
  else
    "$PY" - "$REP_K" "$RC_K" <<'PYEOF' >"$TMP/k_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
rc = int(sys.argv[2])
errs = []
tests = {t["id"]: t for t in rep.get("tests", [])}

def check_status(tid, want_status, want_class, label):
    t = tests.get(tid)
    if t is None:
        errs.append("missing test row: %s (%s)" % (tid, label))
        return
    if t.get("status") != want_status:
        errs.append("%s status=%r expected %s (%s)" % (tid, t.get("status"), want_status, label))
    if t.get("class") != want_class:
        errs.append("%s class=%r expected %s (%s)" % (tid, t.get("class"), want_class, label))

# syn_pass: rocm<0.1 fires on fake env (0.0-fake < 0.1) -> NA
check_status("syn_pass", "na", "na", "rocm<0.1 fires")

# syn_fail: single-row MUST_PASS,rocm>=1.0. Fake env has rocm=0.0-fake (<1.0),
# predicate fails, rocm is a software dim -> SKIP.
check_status("syn_fail", "skip", "skip", "single-row: rocm>=1.0 fails -> SKIP (software dim)")

# syn_skip: rocm<0.1 fires -> NA (piecewise first row)
check_status("syn_skip", "na", "na", "piecewise rocm<0.1 fires")

# syn_crash_abort: multi-term AND rocm<0.1;gpu>=8 both hold -> NA
check_status("syn_crash_abort", "na", "na", "multi-term AND both true")

# syn_crash_segv: sym:hsa_amd_portable_export_dmabuf present -> NA
check_status("syn_crash_segv", "na", "na", "sym present in fake env")

# syn_hang: !sym:libionic (libionic absent) -> NA
check_status("syn_hang", "na", "na", "!sym:libionic absent")

# when_matched: syn_pass was selected by "rocm<0.1"
t_pass = tests.get("syn_pass")
if t_pass is not None:
    wm = t_pass.get("when_matched")
    if wm != "rocm<0.1":
        errs.append("syn_pass when_matched=%r expected 'rocm<0.1'" % wm)

# syn_fail: rocm>=1.0 fails on fake env; rocm is a software dim -> SKIP.
t_fail = tests.get("syn_fail")
if t_fail is None:
    errs.append("syn_fail row missing from report")
elif t_fail.get("status") != "skip":
    errs.append("syn_fail status=%r expected skip (single-row: rocm>=1.0 fails -> SKIP)" % t_fail.get("status"))

if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
    if [ $? -eq 0 ]; then
      pass "when-predicate (fake env: na/must_pass routing, multi-term AND, sym, !sym, when_matched)"
    else
      fail "when-predicate (fake env)" "$(cat "$TMP/k_out.txt")"
      cat "$LOG_K"
    fi
  fi
fi

# ===========================================================================
# Check (l): srun launcher end-to-end. No real Slurm is
# available on this box, so this fakes `srun` with a tiny wrapper script placed
# first in PATH: it parses/ignores srun's own flags up to the program argv and
# execs the remainder (`/bin/sh -c "<cmd>"`) locally. Combined with a fake
# SLURM_JOB_ID (the only other thing --remote-launcher srun validates besides
# --ssh-user), this drives the SAME 2-rank TwoNode path as check (f), but
# through build_srun_argv / the srun exec path in SshLauncher.cpp instead of
# ssh — proving the launcher dispatch, the srun argv shape, and the
# launcher-naming in do_launch's messages all work end-to-end. The hosts are
# 127.0.0.2/127.0.0.3: not "this host" to the launcher (so both ranks go
# through srun), yet still loopback, so rank 1 can dial rank 0's rendezvous.
# ===========================================================================
FAKEBIN="$TMP/fakebin"
mkdir -p "$FAKEBIN"
cat >"$FAKEBIN/srun" <<'SRUNEOF'
#!/bin/sh
# Fake srun: parse/ignore srun's own flags up to the program argv, then exec
# the remainder locally. Mirrors build_srun_argv's argv shape:
#   srun --nodes=1 --ntasks=1 --nodelist=<n> --overlap --export=ALL --quiet \
#        --kill-on-bad-exit=1 /bin/sh -c "<cmd>"
while [ $# -gt 0 ]; do
  case "$1" in
    --nodes=*|--ntasks=*|--nodelist=*|--overlap|--export=ALL|--quiet|--kill-on-bad-exit=*)
      shift ;;
    /bin/sh)
      shift; break ;;
    *)
      echo "fake-srun: unexpected arg before /bin/sh: $1" >&2
      exit 99 ;;
  esac
done
exec /bin/sh "$@"
SRUNEOF
chmod +x "$FAKEBIN/srun"

REP_L="$TMP/rep_srun.json"
LOG_L="$TMP/srun.log"
PATH="$FAKEBIN:$PATH" SLURM_JOB_ID=999999 \
  run_bin "$LOG_L" -n 2 -ppn 1 -hosts 127.0.0.2,127.0.0.3 --remote-launcher srun \
          --filter 'syn2_*' --vendor synthetic --policy "$POLICY/synthetic.csv" \
          --report "$REP_L"
RC_L=$RC

if [ ! -f "$REP_L" ]; then
  fail "srun launcher end-to-end" "no report written: $REP_L"
  cat "$LOG_L"
elif ! grep -q 'rank 0 on 127.0.0.2 (srun), rank 1 on 127.0.0.3 (srun)' "$LOG_L"; then
  fail "srun launcher end-to-end" "launcher banner did not name srun"
  cat "$LOG_L"
else
  "$PY" - "$REP_L" "$RC_L" <<'PYEOF' >"$TMP/l_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
rc = int(sys.argv[2])
errs = []
tests = {t["id"]: t for t in rep.get("tests", [])}

def need(tid):
    t = tests.get(tid)
    if t is None:
        errs.append("missing test row: %s" % tid)
    return t

t = need("syn2_barrier")
if t is not None and t.get("status") != "pass":
    errs.append("syn2_barrier status=%r expected pass (cross-process exchange "
                "over the srun-launched rank failed)" % t.get("status"))

t = need("syn2_r0fail_r1pass")
if t is not None and t.get("status") != "fail":
    errs.append("syn2_r0fail_r1pass status=%r expected fail" % t.get("status"))

ranks = sorted(n.get("rank") for n in rep.get("nodes", []))
if ranks != [0, 1]:
    errs.append("nodes[] ranks=%r expected [0, 1]" % ranks)

if rc != 1:
    errs.append("srun 2-rank gate exit=%d expected 1 (syn2_r0fail_r1pass fails)" % rc)

if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "srun launcher end-to-end (fake srun on PATH, SLURM_JOB_ID set, 2-rank TwoNode path, gate FAIL exit 1)"
  else
    fail "srun launcher end-to-end" "$(cat "$TMP/l_out.txt")"
    cat "$LOG_L"
  fi
fi

# ===========================================================================
# Check (m): --remote-launcher validation errors all exit 2: unknown
# value, srun combined with --ssh-user, srun outside a Slurm allocation, and
# srun combined with --forward-env / --no-forward-env (SLURM_JOB_ID set, so
# the forward-env rejection is what fires).
# ===========================================================================
V1_OUT=$("$BIN" -hosts nosuchhost.invalid --remote-launcher bogus 2>&1 >/dev/null)
RC_V1=$?
V2_OUT=$("$BIN" -hosts nosuchhost.invalid --remote-launcher srun --ssh-user foo 2>&1 >/dev/null)
RC_V2=$?
V3_OUT=$(env -u SLURM_JOB_ID "$BIN" -hosts nosuchhost.invalid --remote-launcher srun 2>&1 >/dev/null)
RC_V3=$?
V4_OUT=$(SLURM_JOB_ID=12345 "$BIN" -hosts nosuchhost.invalid --remote-launcher srun --forward-env ROCM_PATH 2>&1 >/dev/null)
RC_V4=$?
V5_OUT=$(SLURM_JOB_ID=12345 "$BIN" -hosts nosuchhost.invalid --remote-launcher srun --no-forward-env 2>&1 >/dev/null)
RC_V5=$?

if [ "$RC_V1" -eq 2 ] && [ "$RC_V2" -eq 2 ] && [ "$RC_V3" -eq 2 ] &&
   [ "$RC_V4" -eq 2 ] && [ "$RC_V5" -eq 2 ] &&
   echo "$V4_OUT" | grep -q -- '--forward-env' &&
   echo "$V5_OUT" | grep -q -- '--forward-env'; then
  pass "--remote-launcher validation errors (unknown value / srun+--ssh-user / srun without SLURM_JOB_ID / srun+--forward-env / srun+--no-forward-env) all exit 2"
else
  fail "--remote-launcher validation errors" \
       "exit codes: unknown=$RC_V1 (want 2) ssh-user=$RC_V2 (want 2) no-slurm=$RC_V3 (want 2) forward-env=$RC_V4 (want 2) no-forward-env=$RC_V5 (want 2)"
  printf '%s\n%s\n%s\n%s\n%s\n' "$V1_OUT" "$V2_OUT" "$V3_OUT" "$V4_OUT" "$V5_OUT"
fi

# ===========================================================================
# Check (n): --version prints a non-empty harness version and git SHA, and
# report.json carries the same two values in a top-level "harness" object
# (additive; schema_version "1.4").
# ===========================================================================
LOG_N="$TMP/version.log"
run_bin "$LOG_N" --version
RC_N=$RC

if [ "$RC_N" -ne 0 ]; then
  fail "--version exits 0" "exit=$RC_N"
  cat "$LOG_N"
elif ! grep -Eq '^hva [^ ]+ \(git [^)]+\)$' "$LOG_N"; then
  fail "--version output format" "got: $(cat "$LOG_N")"
else
  pass "--version prints 'hva <version> (git <sha>)'"
fi

REP_N="$TMP/rep_version.json"
LOG_N2="$TMP/version_report.log"
run_bin "$LOG_N2" --vendor synthetic --policy "$POLICY/synthetic.csv" \
    --filter 'syn_pass' --report "$REP_N"

if [ ! -f "$REP_N" ]; then
  fail "harness block in report.json" "no report written: $REP_N"
  cat "$LOG_N2"
else
  "$PY" - "$REP_N" <<'PYEOF' >"$TMP/n_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
errs = []
if rep.get("schema_version") != "1.4":
    errs.append("schema_version=%r expected '1.4'" % rep.get("schema_version"))
# A single in-process rank still records its launch shape.
if rep.get("launch") != {"np": 1, "ppn": 1, "hosts": ["localhost"]}:
    errs.append("launch=%r expected {np:1, ppn:1, hosts:[localhost]}" % rep.get("launch"))
harness = rep.get("harness")
if not isinstance(harness, dict):
    errs.append("top-level 'harness' object missing or not a dict: %r" % harness)
else:
    if not harness.get("version"):
        errs.append("harness.version missing/empty: %r" % harness.get("version"))
    if not harness.get("git_sha"):
        errs.append("harness.git_sha missing/empty: %r" % harness.get("git_sha"))
if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "report.json has top-level harness.{version,git_sha}, schema_version 1.4, launch{}"
  else
    fail "harness block in report.json" "$(cat "$TMP/n_out.txt")"
  fi
fi

# ===========================================================================
# Check (o): -n 2 forwards --filter-category (and --filter-class, --hide-na,
# --gid, --device) to its spawned workers, as it does for remote ranks (one
# argv builder, build_worker_args, serves both). Every registered synthetic test shares category "synthetic", so this
# build cannot show --filter-category actually EXCLUDING a test (there is no
# second category to exclude); what this check CAN and does prove is that the
# flag is accepted and parsed cleanly by both execv'd workers (a local
# launcher once silently dropped it, so a worker never saw it and could not
# fail on it either) and that the 2-rank reconciliation still
# produces the exact same result as the equivalent run without the flag
# (check (f)) -- i.e. forwarding it is not a no-op path that happens to also
# not break anything.
# ===========================================================================
REP_O="$TMP/rep2_cat.json"
LOG_O="$TMP/twonode_cat.log"
run_bin "$LOG_O" -n 2 --filter 'syn2_*' --filter-category synthetic \
        --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_O"
RC_O=$RC

if [ ! -f "$REP_O" ]; then
  fail "2-rank --filter-category forwarding" "no report written: $REP_O"
  cat "$LOG_O"
else
  "$PY" - "$REP_O" "$RC_O" <<'PYEOF' >"$TMP/o_out.txt" 2>&1
import json, sys
with open(sys.argv[1]) as f:
    rep = json.load(f)
rc = int(sys.argv[2])
errs = []
tests = {t["id"]: t for t in rep.get("tests", [])}

def need(tid):
    t = tests.get(tid)
    if t is None:
        errs.append("missing test row: %s" % tid)
    return t

t = need("syn2_barrier")
if t is not None and t.get("status") != "pass":
    errs.append("syn2_barrier status=%r expected pass" % t.get("status"))

t = need("syn2_r0fail_r1pass")
if t is not None:
    if t.get("status") != "fail":
        errs.append("syn2_r0fail_r1pass status=%r expected fail" % t.get("status"))
    rf = t.get("reduced_from", {})
    if rf.get("0") != "fail" or rf.get("1") != "pass":
        errs.append("syn2_r0fail_r1pass reduced_from=%r expected {0:fail,1:pass} "
                    "(a worker failed to parse --filter-category?)" % rf)

if rc != 1:
    errs.append("2-rank gate exit=%d expected 1 (syn2_r0fail_r1pass fails)" % rc)

ranks = sorted(n.get("rank") for n in rep.get("nodes", []))
if ranks != [0, 1]:
    errs.append("nodes[] ranks=%r expected [0, 1] "
                "(--filter-category reached both workers)" % ranks)

if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "-n 2 --filter-category synthetic: flag reaches both workers, reconciliation unchanged"
  else
    fail "2-rank --filter-category forwarding" "$(cat "$TMP/o_out.txt")"
    cat "$LOG_O"
  fi
fi

# ===========================================================================
# Check (p): --filter-class narrows the REPORT as well as the run. Regression:
# the reporter used to keep every --filter/--kind-selected test, so each
# MUST_PASS test that --filter-class kept from running was reported as "no
# result produced by any rank (structural failure)". Single-node --filter-class
# na must report only syn_na and pass; -n 2 --filter 'syn2_*'
# --filter-class na must report nothing and pass; both must be filtered=true.
# ===========================================================================
REP_P1="$TMP/rep_fc_na.json"
LOG_P1="$TMP/fc_na.log"
run_bin "$LOG_P1" --filter-class na \
        --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_P1"
RC_P1=$RC
REP_P2="$TMP/rep2_fc_na.json"
LOG_P2="$TMP/twonode_fc_na.log"
run_bin "$LOG_P2" -n 2 --filter 'syn2_*' --filter-class na \
        --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_P2"
RC_P2=$RC

if [ ! -f "$REP_P1" ] || [ ! -f "$REP_P2" ]; then
  fail "--filter-class report selection" "no report written: $REP_P1 / $REP_P2"
  cat "$LOG_P1" "$LOG_P2"
else
  "$PY" - "$REP_P1" "$RC_P1" "$REP_P2" "$RC_P2" <<'PYEOF' >"$TMP/p_out.txt" 2>&1
import json, sys
errs = []
for path, rc, want, label in ((sys.argv[1], int(sys.argv[2]), ["syn_na"], "single-node"),
                              (sys.argv[3], int(sys.argv[4]), [], "-n 2")):
    with open(path) as f:
        rep = json.load(f)
    ids = sorted(t["id"] for t in rep.get("tests", []))
    if ids != want:
        errs.append("%s: tests=%r expected %r" % (label, ids, want))
    if rep.get("filtered") is not True:
        errs.append("%s: filtered=%r expected true" % (label, rep.get("filtered")))
    if rc != 0:
        errs.append("%s: gate exit=%d expected 0" % (label, rc))
if errs:
    print("\n".join(errs)); sys.exit(1)
sys.exit(0)
PYEOF
  if [ $? -eq 0 ]; then
    pass "--filter-class na: report holds only NA tests (single-node and -n 2), filtered=true, gate PASS"
  else
    fail "--filter-class report selection" "$(cat "$TMP/p_out.txt")"
    cat "$LOG_P1" "$LOG_P2"
  fi
fi

# ===========================================================================
# Check (q): worker deadline watchdog. syn2_hang (ACCEPT_SYN_HANG=1)
# makes both -n 2 workers spin forever in-process (a TwoNode test
# has no per-test timeout, see Runner::run_in_process). --launch-timeout 3
# gives each worker --deadline-sec 13 (launch_timeout+10); its own watchdog
# thread must SIGKILL the worker's process group. The launcher's own deadline
# (3s) is still the first to fire here; either way the launcher observes an abnormal child exit
# and returns 4. Bounded with `timeout` so a regression here fails the check
# instead of hanging the whole selftest; the pgrep below is scoped to THIS
# worktree's binary path (not a bare 'hva --worker') because other agents run
# their own hva builds concurrently on this host.
# ===========================================================================
LOG_Q="$TMP/hang.log"
timeout 30 env ACCEPT_SYN_HANG=1 "$BIN" -n 2 --filter syn2_hang \
    --launch-timeout 3 --vendor synthetic --policy "$POLICY/synthetic.csv" \
    >"$LOG_Q" 2>&1
RC_Q=$?

# Scoped stray-process check. The launcher execv's local ranks as "/proc/self/exe" with
# that LITERAL string as argv[0] (so the worker's cmdline does NOT contain
# $BIN's path -- `pgrep -f "$BIN --worker"` would never match). Instead:
# shortlist candidates with a plain '--worker' cmdline match, then keep only
# the ones whose /proc/<pid>/exe resolves to THIS worktree's built binary.
# That is the scoping this host actually needs: other agents build and run
# their OWN hva binaries concurrently (different real path => filtered out),
# so this never mistakes their workers for a leak from this run.
BIN_REAL="$(readlink -f "$BIN" 2>/dev/null || printf '%s' "$BIN")"
stray_workers() {
  local pid exe_real out=""
  for pid in $(pgrep -f -- '--worker' 2>/dev/null); do
    exe_real="$(readlink -f "/proc/$pid/exe" 2>/dev/null)" || continue
    [ "$exe_real" = "$BIN_REAL" ] && out="$out $pid"
  done
  printf '%s\n' "$out" | xargs -n1 2>/dev/null
}

if [ "$RC_Q" -eq 124 ]; then
  fail "worker deadline watchdog" \
       "run HUNG (timeout tripped at 30s); watchdog did not fire"
  cat "$LOG_Q"
  # Best-effort: do not leave the hang running for the rest of the suite.
  STRAY="$(stray_workers)"
  [ -n "$STRAY" ] && kill -9 $STRAY 2>/dev/null
elif [ "$RC_Q" -ne 4 ]; then
  fail "worker deadline watchdog" "exit=$RC_Q expected 4 (abnormal worker exit)"
  cat "$LOG_Q"
  STRAY="$(stray_workers)"
  [ -n "$STRAY" ] && kill -9 $STRAY 2>/dev/null
else
  # Give init a moment to reap the SIGKILL'd workers before the stray check.
  STRAY=""
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    STRAY="$(stray_workers)"
    [ -z "$STRAY" ] && break
    sleep 0.3
  done
  if [ -z "$STRAY" ]; then
    pass "worker deadline watchdog (exit 4, no stray hva --worker processes)"
  else
    fail "worker deadline watchdog" "stray worker process(es) remain: $STRAY"
    kill -9 $STRAY 2>/dev/null
  fi
fi

# ===========================================================================
# Check (r): SIGTERM to a launcher-spawned worker also kills its active
# isolated test. syn_spawn_grandchild_hang runs isolated, in its own process
# group, and forks a grandchild that writes its pid to ACCEPT_GC_PIDFILE. Once
# that file exists, SIGTERM the worker (what the launcher sends on Ctrl-C).
# The worker, its isolated child and the grandchild must all be gone; before
# the fix the child's group outlived the worker. --deadline-sec 60 arms the
# worker's handlers without the deadline firing during the check. The
# fixture's own 2s timeout is the race to beat: the pidfile appears in
# milliseconds.
# ===========================================================================
R_PIDFILE="$TMP/r_gc.pid"
LOG_R="$TMP/r.log"
rm -f "$R_PIDFILE"
ACCEPT_GC_PIDFILE="$R_PIDFILE" "$BIN" --worker --rank 0 --size 1 \
    --results-out "$TMP/r_results.kv" --filter syn_spawn_grandchild_hang \
    --isolate all --deadline-sec 60 --vendor synthetic \
    --policy "$POLICY/synthetic.csv" >"$LOG_R" 2>&1 &
W_PID=$!
for _ in $(seq 1 50); do [ -s "$R_PIDFILE" ] && break; sleep 0.02; done
R_CHILD="$(pgrep -P "$W_PID" 2>/dev/null | head -n1)"
R_GC="$(head -n1 "$R_PIDFILE" 2>/dev/null | tr -dc '0-9')"
kill -TERM "$W_PID" 2>/dev/null
wait "$W_PID" 2>/dev/null
R_ALIVE=""
for _ in 1 2 3 4 5 6 7 8 9 10; do
  R_ALIVE=""
  for p in $R_CHILD $R_GC; do kill -0 "$p" 2>/dev/null && R_ALIVE="$R_ALIVE $p"; done
  [ -z "$R_ALIVE" ] && break
  sleep 0.2
done
if [ -z "$R_CHILD" ] || [ -z "$R_GC" ]; then
  fail "worker SIGTERM kills isolated test" \
       "setup: isolated child '$R_CHILD' / grandchild '$R_GC' not seen before SIGTERM"
  cat "$LOG_R"
  [ -n "$R_GC" ] && kill -9 "$R_GC" 2>/dev/null
elif [ -n "$R_ALIVE" ]; then
  fail "worker SIGTERM kills isolated test" "still alive after worker SIGTERM:$R_ALIVE"
  kill -9 $R_ALIVE 2>/dev/null
else
  pass "worker SIGTERM kills isolated test (child $R_CHILD and grandchild $R_GC are dead)"
fi

# ===========================================================================
# Check (s): Ctrl-C on an -n 2 launcher takes its workers down. Both
# workers hang in syn2_hang, in their own process groups (outside the
# terminal's foreground group), so only the launcher's handler can reach
# them. SIGINT the launcher once both workers exist; all three must be gone.
# ===========================================================================
ACCEPT_SYN_HANG=1 "$BIN" -n 2 --filter syn2_hang --vendor synthetic \
    --policy "$POLICY/synthetic.csv" >"$TMP/s.log" 2>&1 &
S_LAUNCHER=$!
S_WORKERS=""
for _ in $(seq 1 100); do
  S_WORKERS="$(pgrep -P "$S_LAUNCHER" 2>/dev/null | xargs)"
  [ "$(echo "$S_WORKERS" | wc -w)" -eq 2 ] && break
  sleep 0.05
done
kill -INT "$S_LAUNCHER" 2>/dev/null
wait "$S_LAUNCHER" 2>/dev/null
S_ALIVE=""
for _ in 1 2 3 4 5 6 7 8 9 10; do
  S_ALIVE=""
  for p in $S_WORKERS; do kill -0 "$p" 2>/dev/null && S_ALIVE="$S_ALIVE $p"; done
  [ -z "$S_ALIVE" ] && break
  sleep 0.2
done
if [ "$(echo "$S_WORKERS" | wc -w)" -ne 2 ]; then
  fail "-n 2 Ctrl-C cleanup" "setup: workers '$S_WORKERS' not seen"
  cat "$TMP/s.log"
  [ -n "$S_WORKERS" ] && kill -9 $S_WORKERS 2>/dev/null
elif [ -n "$S_ALIVE" ]; then
  fail "-n 2 Ctrl-C cleanup" "workers still alive after SIGINT:$S_ALIVE"
  kill -9 $S_ALIVE 2>/dev/null
else
  pass "-n 2 Ctrl-C cleanup (workers $S_WORKERS are gone)"
fi

# ===========================================================================
# Check (t): the deadline kill does not wait on a stalled stderr. The worker's
# stderr is a FIFO whose reader never reads, pre-filled so any write blocks.
# Rank 1 retries connecting to a closed rendezvous port; --deadline-sec 1
# must still end it in about a second. Before the fix, the watchdog's
# fprintf blocked and the worker ran until the outer `timeout`.
# ===========================================================================
T_FIFO="$TMP/t.fifo"
mkfifo "$T_FIFO"
sleep 30 <"$T_FIFO" &
T_READER=$!
exec 3>"$T_FIFO"
head -c 65536 /dev/zero >&3
T_T0=$(date +%s)
timeout 15 "$BIN" --worker --rank 1 --size 2 --rendezvous 127.0.0.1:1 \
    --results-out "$TMP/t.kv" --deadline-sec 1 --filter syn2_barrier \
    --vendor synthetic 2>&3
RC_T=$?
T_ELAPSED=$(( $(date +%s) - T_T0 ))
exec 3>&-
kill "$T_READER" 2>/dev/null
wait "$T_READER" 2>/dev/null
if [ "$RC_T" -eq 124 ] || [ "$T_ELAPSED" -gt 5 ]; then
  fail "deadline kill with stalled stderr" \
       "exit=$RC_T after ${T_ELAPSED}s (watchdog blocked on stderr?)"
else
  pass "deadline kill with stalled stderr (exit $RC_T after ${T_ELAPSED}s)"
fi

# ===========================================================================
# Check (u): -n / -ppn / -hosts validation and the removed flags all exit 2,
# before anything is launched: -n 0 (at least 1 rank), -n 2 -ppn 1 on one
# host (does not fit), a duplicate host, two hosts without -n (it would
# quietly run one rank), and the old --local-ranks / --nodes flags.
# ===========================================================================
U_FAILS=""
u_expect2() {
  local label="$1"; shift
  local out
  out=$("$BIN" "$@" --vendor synthetic --policy "$POLICY/synthetic.csv" \
        --report "$TMP/rep_u.json" 2>&1 >/dev/null)
  local rc=$?
  [ "$rc" -eq 2 ] || U_FAILS="$U_FAILS
$label: exit=$rc (want 2): $out"
}
u_expect2 "-n 0"               -n 0
u_expect2 "-n 2 -ppn 1"        -n 2 -ppn 1
u_expect2 "duplicate host"     -n 2 -ppn 1 -hosts nosuch.invalid,nosuch.invalid
u_expect2 "2 hosts without -n" -hosts nosuch1.invalid,nosuch2.invalid
u_expect2 "--local-ranks"      --local-ranks 2
u_expect2 "--nodes"            --nodes nosuch1.invalid,nosuch2.invalid
if [ -n "$U_FAILS" ]; then
  fail "launch validation" "$U_FAILS"
elif [ -f "$TMP/rep_u.json" ]; then
  fail "launch validation" "a rejected invocation wrote a report"
else
  pass "launch validation (-n 0 / does-not-fit / duplicate host / 2 hosts without -n / removed --local-ranks and --nodes) all exit 2"
fi

# ===========================================================================
# Check (v): one local rank and one remote rank in the same run. -hosts
# 127.0.0.1,127.0.0.2 puts rank 0 on this host (fork/exec) and rank 1 on
# "another" host, started through the fake srun from check (l). Rank 0's
# rendezvous is then advertised under this machine's hostname, so the check is
# skipped when that name does not resolve to an IPv4 address this host owns
# (a stale DNS record would send rank 1 to another machine).
# ===========================================================================
if ! "$PY" -c '
import socket
s = socket.socket()
s.bind((socket.gethostbyname(socket.gethostname()), 0))' >/dev/null 2>&1; then
  pass "mixed local + srun ranks (SKIPPED: hostname '$(hostname)' does not resolve to this host)"
else
  REP_V="$TMP/rep_mixed.json"
  LOG_V="$TMP/mixed.log"
  PATH="$FAKEBIN:$PATH" SLURM_JOB_ID=999999 \
    run_bin "$LOG_V" -n 2 -ppn 1 -hosts 127.0.0.1,127.0.0.2 --remote-launcher srun \
            --filter 'syn2_barrier' --vendor synthetic --policy "$POLICY/synthetic.csv" \
            --report "$REP_V"
  RC_V=$RC
  if ! grep -q 'rank 0 on 127.0.0.1 (local), rank 1 on 127.0.0.2 (srun)' "$LOG_V"; then
    fail "mixed local + srun ranks" "launch line did not show one local and one srun rank"
    cat "$LOG_V"
  elif [ "$RC_V" -ne 0 ] || [ ! -f "$REP_V" ]; then
    fail "mixed local + srun ranks" "exit=$RC_V (want 0, syn2_barrier passes)"
    cat "$LOG_V"
  elif ! "$PY" -c '
import json, sys
rep = json.load(open(sys.argv[1]))
t = {t["id"]: t for t in rep["tests"]}.get("syn2_barrier", {})
ok = (t.get("status") == "pass" and
      rep.get("launch") == {"np": 2, "ppn": 1, "hosts": ["127.0.0.1", "127.0.0.2"]})
sys.exit(0 if ok else 1)' "$REP_V"; then
    fail "mixed local + srun ranks" "syn2_barrier not pass or launch{} wrong in $REP_V"
    cat "$LOG_V"
  else
    pass "mixed local + srun ranks (rank 0 local, rank 1 via srun, syn2_barrier pass, launch{} recorded)"
  fi
fi

# ===========================================================================
# Check (w): GPU / HCA selection on the fake env (GPUs 0-3 nearest bnxt_re0,
# GPUs 4-7 nearest bnxt_re1). -n 2 --device 0,4 gives each local rank its own
# GPU and, by affinity, its own NIC; --hca alone picks the nearest GPU; a
# non-nearest pair runs with a note; each rank prints a "topology:" header.
# A NIC name in --device, a list that is neither 1 nor -ppn entries long, and
# a --device / --hca this host does not have are errors (exit 2).
# ===========================================================================
REP_W="$TMP/rep_sel.json"
LOG_W="$TMP/sel.log"
ACCEPT_FAKE_ENV=1 run_bin "$LOG_W" -n 2 --device 0,4 --filter 'syn2_barrier' \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_W"
RC_W1=$RC
REP_W2="$TMP/rep_sel_hca.json"
LOG_W2="$TMP/sel_hca.log"
ACCEPT_FAKE_ENV=1 run_bin "$LOG_W2" --hca bnxt_re1 --filter 'syn_pass' \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_W2"
RC_W2=$RC
LOG_W3="$TMP/sel_far.log"
ACCEPT_FAKE_ENV=1 run_bin "$LOG_W3" --hca bnxt_re1 --device 0 --filter 'syn_pass' \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$TMP/rep_sel_far.json"
RC_W3=$RC
run_bin "$TMP/sel_bad1.log" --device mlx5_0 --filter 'syn_pass'
RC_W4=$RC
run_bin "$TMP/sel_bad2.log" -n 2 --hca a,b,c --filter 'syn2_barrier'
RC_W5=$RC
ACCEPT_FAKE_ENV=1 run_bin "$TMP/sel_bad3.log" --device 9 --hca mlx5_9 --filter 'syn_pass' \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$TMP/rep_sel_bad3.json"
RC_W6=$RC

if [ "$RC_W1" -ne 0 ] || [ "$RC_W2" -ne 0 ] || [ "$RC_W3" -ne 0 ]; then
  fail "GPU/HCA selection" "exit codes $RC_W1/$RC_W2/$RC_W3 (want 0/0/0)"
  cat "$LOG_W" "$LOG_W2" "$LOG_W3"
elif [ "$RC_W4" -ne 2 ] || ! grep -q 'use --hca for the RDMA device' "$TMP/sel_bad1.log"; then
  fail "GPU/HCA selection" "--device mlx5_0: exit $RC_W4 (want 2 with a --hca hint)"
  cat "$TMP/sel_bad1.log"
elif [ "$RC_W5" -ne 2 ] || ! grep -q -- '--hca lists 3 entries' "$TMP/sel_bad2.log"; then
  fail "GPU/HCA selection" "-n 2 --hca a,b,c: exit $RC_W5 (want 2)"
  cat "$TMP/sel_bad2.log"
elif [ "$RC_W6" -ne 2 ] || [ -f "$TMP/rep_sel_bad3.json" ] ||
     ! grep -q '^error: GPU 9 is not visible on this host; HCA mlx5_9 is not present on this host$' \
       "$TMP/sel_bad3.log"; then
  fail "GPU/HCA selection" "--device 9 --hca mlx5_9: exit $RC_W6 (want 2, no report)"
  cat "$TMP/sel_bad3.log"
elif ! grep -q 'note: HCA bnxt_re1 is not the nearest NIC to GPU 0 (nearest: bnxt_re0)' "$LOG_W3"; then
  fail "GPU/HCA selection" "--hca bnxt_re1 --device 0 printed no note"
  cat "$LOG_W3"
elif ! grep -q '^topology: rank 1 on [^:]*: GPU 4 (user), HCA bnxt_re1 (affinity)$' "$LOG_W" ||
     ! grep -q '^topology: GPU 4 (affinity), HCA bnxt_re1 (user)$' "$LOG_W2"; then
  fail "GPU/HCA selection" "missing or wrong 'topology:' header"
  cat "$LOG_W" "$LOG_W2"
elif ! "$PY" - "$REP_W" "$REP_W2" <<'PYEOF' >"$TMP/w_out.txt" 2>&1
import json, sys
errs = []
def sel(path):
    return [n.get("topology") for n in json.load(open(path)).get("nodes", [])]
want = [{"hca": "bnxt_re0", "hca_vendor": "thor", "gpu": 0, "hca_source": "affinity",
         "gpu_source": "user", "local": True, "note": None},
        {"hca": "bnxt_re1", "hca_vendor": "thor", "gpu": 4, "hca_source": "affinity",
         "gpu_source": "user", "local": True, "note": None}]
if sel(sys.argv[1]) != want:
    errs.append("-n 2 --device 0,4: %r" % sel(sys.argv[1]))
want = [{"hca": "bnxt_re1", "hca_vendor": "thor", "gpu": 4, "hca_source": "user",
         "gpu_source": "affinity", "local": True, "note": None}]
if sel(sys.argv[2]) != want:
    errs.append("--hca bnxt_re1: %r" % sel(sys.argv[2]))
if errs:
    print("\n".join(errs)); sys.exit(1)
PYEOF
then
  fail "GPU/HCA selection" "$(cat "$TMP/w_out.txt")"
else
  pass "GPU/HCA selection (-n 2 --device 0,4 -> bnxt_re0/bnxt_re1, --hca bnxt_re1 -> GPU 4, far pair noted, headers printed, bad --device / list length / missing GPU+HCA exit 2)"
fi

# ===========================================================================
# Check (x): more than 2 ranks. -n 3 on one host runs the single-rank tests on
# every rank, each on its own GPU (= local rank), and leaves the two-rank tests
# out with a note.
# ===========================================================================
REP_X="$TMP/rep_n3.json"
LOG_X="$TMP/n3.log"
# The glob selects exactly syn_pass and syn2_barrier.
ACCEPT_FAKE_ENV=1 run_bin "$LOG_X" -n 3 --filter 'syn[2_][_p][ba][as][sr]*' \
    --vendor synthetic --policy "$POLICY/synthetic.csv" --report "$REP_X"
RC_X=$RC
if [ "$RC_X" -ne 0 ] || [ ! -f "$REP_X" ]; then
  fail "-n 3" "exit=$RC_X (want 0)"
  cat "$LOG_X"
elif ! grep -q '^note: 1 two-rank test(s) not run: they need -n 2$' "$LOG_X"; then
  fail "-n 3" "no note about the two-rank test left out"
  cat "$LOG_X"
elif ! "$PY" -c '
import json, sys
rep = json.load(open(sys.argv[1]))
ok = ([(t["id"], t["status"]) for t in rep["tests"]] == [("syn_pass", "pass")] and
      [n["topology"]["gpu"] for n in rep["nodes"]] == [0, 1, 2] and
      rep.get("launch") == {"np": 3, "ppn": 3, "hosts": ["localhost"]})
sys.exit(0 if ok else 1)' "$REP_X"; then
  fail "-n 3" "want syn_pass only, GPUs 0/1/2, launch np 3 in $REP_X"
  cat "$LOG_X"
else
  pass "-n 3 (syn_pass on 3 ranks / GPUs 0-2, syn2_barrier left out with a note)"
fi

# ===========================================================================
# Check (y): a host given as one of this machine's interface addresses is
# local. With -hosts 127.0.0.1,<this host's IP> and an ssh that always fails,
# the run only passes if both ranks are fork/exec'd here. The IP is the source
# address of the default route (a UDP connect sends nothing); skipped without
# one.
# ===========================================================================
SELF_IP=$("$PY" -c '
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.connect(("192.0.2.1", 9))
print(s.getsockname()[0])' 2>/dev/null)
if [ -z "$SELF_IP" ] || [ "${SELF_IP#127.}" != "$SELF_IP" ]; then
  pass "host by address is local (SKIPPED: no default-route address)"
else
  LOG_Y="$TMP/self_ip.log"
  NOSSH="$TMP/nossh"
  mkdir -p "$NOSSH"
  printf '#!/bin/sh\necho "fake ssh: should not be called" >&2\nexit 255\n' >"$NOSSH/ssh"
  chmod +x "$NOSSH/ssh"
  PATH="$NOSSH:$PATH" run_bin "$LOG_Y" -n 2 -ppn 1 -hosts "127.0.0.1,$SELF_IP" \
      --filter 'syn2_barrier' --vendor synthetic --policy "$POLICY/synthetic.csv" \
      --report "$TMP/rep_self_ip.json"
  RC_Y=$RC
  if [ "$RC_Y" -ne 0 ] ||
     ! grep -q "rank 0 on 127.0.0.1 (local), rank 1 on $SELF_IP (local)" "$LOG_Y"; then
    fail "host by address is local" "exit=$RC_Y; want both ranks local"
    cat "$LOG_Y"
  else
    pass "host by address is local (-hosts 127.0.0.1,$SELF_IP: both ranks fork/exec'd)"
  fi
fi

# ===========================================================================
# Check (z): auto-selected policy (no --policy, no --vendor) on the fake env
# (vendor thor from PCI ID 0x14e4, no mapped GPU key, so the lookup is
# <binary_dir>/policy/thor.csv). A copy of the binary in a scratch dir controls
# what policy/ holds. Missing: an ERROR line naming the keys and the path
# tried, discovery mode in the summary and report.json `policy`, exit code
# still the gate verdict (syn_pass passes -> 0). Present: gate mode, no ERROR.
# ===========================================================================
AUTO_DIR="$TMP/auto"
mkdir -p "$AUTO_DIR/policy"
cp "$BIN" "$AUTO_DIR/hva"
LOG_Z1="$TMP/auto_missing.log"
REP_Z1="$TMP/rep_auto_missing.json"
( ACCEPT_FAKE_ENV=1 "$AUTO_DIR/hva" --filter syn_pass --report "$REP_Z1" >"$LOG_Z1" 2>&1 )
RC_Z1=$?
cp "$POLICY/synthetic.csv" "$AUTO_DIR/policy/thor.csv"
LOG_Z2="$TMP/auto_present.log"
REP_Z2="$TMP/rep_auto_present.json"
( ACCEPT_FAKE_ENV=1 "$AUTO_DIR/hva" --filter syn_pass --report "$REP_Z2" >"$LOG_Z2" 2>&1 )
RC_Z2=$?
Z_TRIED="$AUTO_DIR/policy/thor.csv"
if [ "$RC_Z1" -ne 0 ] || [ "$RC_Z2" -ne 0 ]; then
  fail "auto-selected policy" "exit codes $RC_Z1/$RC_Z2 (want 0/0: syn_pass passes)"
  cat "$LOG_Z1" "$LOG_Z2"
elif ! grep -qxF "ERROR: no policy for gpu=gfx-fake nic=thor (tried: $Z_TRIED); hca: bnxt_re0 vendor=thor (pci 0x14e4:0x1760, subsystem 0x0000); running all tests as MUST_PASS. Pass --policy or --vendor." "$LOG_Z1" ||
     ! grep -qF 'report: mode=discovery policy=none | ' "$LOG_Z1" ||
     ! grep -qxF 'policy: none, discovery mode (auto: gpu=none nic=thor)' "$LOG_Z1" ||
     ! grep -qxF 'hca: bnxt_re0 vendor=thor (pci 0x14e4:0x1760, subsystem 0x0000)' "$LOG_Z1"; then
  fail "auto-selected policy" "missing ERROR / summary / header line when no policy is found"
  cat "$LOG_Z1"
elif grep -q '^ERROR:' "$LOG_Z2" ||
     ! grep -qxF "policy: $Z_TRIED (auto: gpu=none nic=thor)" "$LOG_Z2"; then
  fail "auto-selected policy" "auto-selected thor.csv not reported as the policy in use"
  cat "$LOG_Z2"
elif ! "$PY" - "$REP_Z1" "$REP_Z2" "$Z_TRIED" <<'PYEOF' >"$TMP/z_out.txt" 2>&1
import json, sys
errs = []
tried = sys.argv[3]
missing = json.load(open(sys.argv[1]))
present = json.load(open(sys.argv[2]))
want = {"path": None, "selected_by": "auto", "key": "thor", "gpu_key": None,
        "nic_key": "thor", "tried": [tried]}
if missing.get("mode") != "discovery" or missing.get("policy") != want:
    errs.append("missing: mode=%r policy=%r" % (missing.get("mode"), missing.get("policy")))
want = dict(want, path=tried)
if present.get("mode") != "gate" or present.get("policy") != want:
    errs.append("present: mode=%r policy=%r" % (present.get("mode"), present.get("policy")))
if errs:
    print("\n".join(errs)); sys.exit(1)
PYEOF
then
  fail "auto-selected policy" "$(cat "$TMP/z_out.txt")"
else
  pass "auto-selected policy (missing: ERROR + mode=discovery policy=none + report policy{}, exit 0; present: gate, policy.path set)"
fi

# ---------------------------------------------------------------------------
# Final verdict.
# ---------------------------------------------------------------------------
printf '\n'
if [ "$FAILURES" -eq 0 ]; then
  printf 'SELFTEST PASSED (%d checks, %d failures)\n' "$CHECKS" "$FAILURES"
  exit 0
else
  printf 'SELFTEST FAILED (%d checks, %d failures)\n' "$CHECKS" "$FAILURES"
  exit 1
fi
