# Policy reference

A policy is a per-platform CSV (`policy/<gpu>_<nic>.csv`, e.g. `mi350_thor.csv`)
that tells the gate how to treat each test on that platform. It decouples "what the test observed" (pass/fail/
skip) from "what that means here" (required, not-applicable, known-bug).

## Format

```
test,class,when,expected,ticket,reason
```

- Split on the **first 5 commas**; `reason` is the free-form remainder and may
  contain commas (no quoting).
- `#` lines and blank lines are ignored.
- `test` may be an exact id or an fnmatch glob (`Vmm_*`). On overlap, the longest
  literal prefix wins; exact ids beat globs.
- A test may appear on multiple rows with different `when` guards; the first row
  whose `when` matches the environment applies, so put specific rows before a
  catch-all row.

Example (from `policy/mi350_ionic.csv`):

```csv
Memcpy_H2D_Sync,MUST_PASS,,,,
StreamGetId_Stable,MUST_PASS,rocm>=7.1,,,requires hipStreamGetId (ROCm >= 7.1)
Texture_Object_Lifecycle,NA,,,,no image hw on CDNA3+ (gfx950)
Vmm_Map_NoDeadlock_KernelInFlight,KNOWN_FAILURE,,fail,ROCM-25387,hipMemMap deadlock behind in-flight kernel
```

## Columns

### class (required)

| class | meaning | gate on Fail | gate on Skip | gate on Pass |
|---|---|---|---|---|
| `MUST_PASS` | must pass on this platform | fails | fails | ok |
| `SKIP` | software-gated absence is acceptable | (n/a, reported as skip) | neutral | ok |
| `NA` | permanently not applicable on this hardware | (n/a, reported as na) | neutral | ok |
| `KNOWN_FAILURE` | tracked bug | reproduced -> **still fails** (unless `--allow-known-failures`) | - | unexpected pass -> **fails**, flagged "possibly fixed" |

A registered test that is not listed in the (present) policy is **not run at
all** (`classify_and_partition` silently excludes it — the policy is the
authoritative run list, there is no `UNCLASSIFIED` class and no gate-neutral
"ran but doesn't count" outcome); use `--lint` to find tests missing from the
policy. Discovery mode (no policy file at all) is different: it treats every
test as `MUST_PASS` and runs all of them.

`KNOWN_FAILURE` always surfaces as `FAIL` by design to keep the bug
visible; by default the gate goes red too, and goes green only once the bug is
fixed (reclassify to `MUST_PASS`) or the behavior becomes permanent
(reclassify to `NA`).

`--allow-known-failures` relaxes the gate, not the reported status: an
exactly-reproduced `KNOWN_FAILURE` still shows `FAIL`/"known failure", but
`gate_fail` becomes `false`. A mismatch ("known failure possibly fixed")
still fails the gate regardless — that's the signal a human needs to
reclassify the policy. Off by default.

### when (optional)

Gates the row on the runtime environment. Multiple terms join with `;` (AND). If
`when` does not match, the next row for that test id (by declaration order) is
tried. If no row's `when` matches but at least one row exists for the test id,
the test is **not run**. Its class is synthesized from the first row's `when`,
not copied from that row's class: `SKIP` when every term of that predicate is
software-gated (`rocm`, `driver`, `fw`, `sym:`, `!sym:`), and `NA` otherwise
(e.g. a `gpu` term). The first row's ticket and reason are kept; an empty
reason becomes "no predicate matched (environment does not satisfy any when
clause)". `when_matched` is left unset. So `test_x,MUST_PASS,rocm>=7.1,,,` on a
ROCm 7.0 host reports `skip`, not a `MUST_PASS` failure. Add a catch-all row
(empty `when`) to choose the class explicitly. Only a test id with **no row at
all** (no exact match, no matching glob) is unlisted and not run (see above).

| term | true when |
|---|---|
| `rocm>=7.1`, `rocm<7.0`, `rocm>7.0.2` | ROCm release version comparison (dotted, zero-padded) |
| `driver<6.0` | driver version comparison |
| `fw<100.0` | RDMA firmware version comparison |
| `gpu<2`, `gpu>=2` | visible GPU count |
| `sym:hipStreamGetId` | the runtime exports this symbol |
| `!sym:libionic` | the runtime does NOT export this symbol |

`rocm` terms compare the ROCm **release** version (`environment.rocm_version`,
e.g. `10.1.0`), never the HIP version: from ROCm 10.x the two diverge (ROCm 10.1
ships HIP 7.16), and the HIP version is reported only as
`environment.hip_version`. When the release version can't be determined, every
`rocm` term is false (the row doesn't apply), and a test that then matches no
row but has a `rocm` term in any of its rows runs as `MUST_PASS` instead of the
synthesized `SKIP`/`NA` (reason "ROCm release version unknown; rocm-gated rows
could not be evaluated"), so an unreadable version can't silently skip tests.
The run header prints
`ERROR: ROCm release version unknown (tried: …); tests with rocm-gated rows run as MUST_PASS`.

Common pattern — require on new stacks, mark NA on old ones:

```csv
test_x,NA,rocm<7.0,,T-1,needs ROCm 7.0+
test_x,MUST_PASS,,,,
```

### expected (KNOWN_FAILURE only)

The expected reduced status: `fail` (default), `pass`, `skip`, or `none`. When the
observed reduced status matches, the note is "known failure" (reproduced); on a
mismatch (e.g. it now passes) the test is flagged "possibly fixed".

### ticket / reason

`ticket` is a tracker id (e.g. `ROCM-25387`), surfaced in the report. `reason` is
free text shown next to `SKIP`/`NA`/`KNOWN_FAILURE` lines and in the report.

## Vendor selection

The policy file is chosen by this priority:

1. `--policy <file>` — used directly (highest priority).
2. `--vendor <name>` — selects `<binary_dir>/policy/<name>.csv`.
3. auto-detected platform — prefer `<binary_dir>/policy/<gpu>_<nic>.csv`
   (e.g. `mi350_thor.csv`), else fall back to the bare NIC file
   `<binary_dir>/policy/<nic>.csv`, else discovery. `<gpu>` comes from a
   gfx->marketing map (`gfx950`->`mi350`, `gfx942`->`mi300`, `gfx90a`->`mi250`;
   unmapped arch => no prefix, straight to `<nic>.csv`); `<nic>` is the detected
   NIC vendor (`connectx` / `thor` / `ionic`). A host with GPUs but no known NIC
   uses `<gpu>.csv` (e.g. `mi350.csv`; `gpu.csv` for an unmapped arch), else
   discovery; a host with neither uses `synthetic.csv`.

**NIC vendor detection.** Each RDMA device's vendor comes from its PCI vendor
ID, `/sys/class/infiniband/<dev>/device/vendor`: `0x15b3` -> `connectx`,
`0x14e4` -> `thor`, `0x1dd8` -> `ionic`, anything else or unreadable ->
`unknown`. The device name is not used, so renamed devices (`rdma0`,
`rocep65s0f0`) are detected correctly. Each device in the report records
`vendor`, `vendor_source` (`pci`, or `none` when the ID was unreadable),
`pci_vendor`, `pci_device` and `pci_subsystem_device` (the last two identify
the NIC model and are not used for the lookup). `<nic>` is the vendor of
**this rank's HCA** (`--hca`, or the GPU's nearest NIC); if the node's other
RDMA devices with an active port have a different vendor, a `WARN` lists the
devices per vendor. In a multi-rank run the launcher picks the policy from its
own HCA; a rank whose HCA vendor differs gets a `WARN`.

If the resolved file is missing in cases 2-3 (default dir), the suite enters
discovery mode: all tests run as `MUST_PASS`. With `--vendor` that is a `WARN`;
with auto-selection it is an `ERROR` line naming the detected keys and every
path tried, plus the HCA's PCI IDs
(`ERROR: no policy for gpu=... nic=... (tried: ...); hca: ...`), the summary
reads `mode=discovery policy=none`, and `report.json` `policy.path` is `null`.
The exit code is still the gate verdict. If `--policy <file>` names a file that
does not exist, that is a hard error (typo guard), not discovery.

The run header prints the policy in use (`policy: <path> (auto: gpu=... nic=...)`,
or `policy: none, discovery mode (...)`), and `report.json` records it in the
top-level `policy` object: `path`, `selected_by` (`policy` / `vendor` /
`auto`), `key`, `gpu_key` / `nic_key` (auto only) and `tried`.

## Shipped policies

Each platform has **one** file covering both its verbs and HIP tests (verbs test
ids are `vat_*`, HIP tests are CamelCase, so they never collide):

- `policy/mi350_ionic.csv` — MI350 (gfx950) + the ionic NIC: verbs + HIP.
- `policy/mi350_thor.csv` — MI350 (gfx950) + Thor (bnxt_re NIC): verbs + HIP.
- `policy/synthetic.csv` — the harness synthetic set.

See [NEW_PLATFORM.md](NEW_PLATFORM.md) for authoring a new one from a discovery run,
and [ADDING_A_TEST.md](ADDING_A_TEST.md) for adding a row when you add a test.
