# Mutation testing

Line and branch coverage show which code ran. They do not show whether the tests would notice a wrong result.
Mutation testing changes one operator or constant of a module at a time and runs the module's tests. A change that
the tests do not notice "survives", and marks behaviour that no test pins down.

SCPN Control runs [mutmut](https://mutmut.readthedocs.io/) 2.5.1, pinned with hashes in
`requirements/ci-mutation.txt`, on a small set of decision modules. It holds their survivors under a recorded
ceiling. The aim is to extend the target set over time, not to chase a perfect score on one file.

## Targets

| Target | Module | Tests (runner) | Mutants | Survived | Timed out |
|---|---|---|---:|---:|---:|
| `pid-controller` | `control/pid_controller.py` | `tests/test_pid_controller.py` (`pid_controller.sh`) | 74 | 1 | 0 |
| `volt-second-core` | `control/volt_second_core.py` | `tests/test_volt_second_manager.py`, `test_volt_second_core_numeric.py`, `test_volt_second_profiles_numeric.py`, `test_volt_second_core_contract.py` (`volt_second_core.sh`) | 169 | 11 | 0 |
| `halo-current-model` | `control/_halo_current_model.py` | `tests/test_halo_re_physics.py`, `test_halo_nonfinite_guards.py`, `test_halo_re_numerical_guards.py`, `test_halo_current_contract.py` (`halo_current_model.sh`) | 146 | 1 | 0 |

Measured on 2026-12-08 with mutmut 2.5.1 on Python 3.12 (`tools/mutation_survivor_ceiling.toml` records the counts with
the SHA-256 of each module). The `pid-controller` ceiling was lowered from 15 to 1 on 2026-12-09, after the tests
below killed 14 survivors. The `volt-second-core` ceiling was lowered from 82 to 11, and the
`halo-current-model` ceiling from 72 to 1, the same day.

Each target has a runner in `tools/mutation_runners/`. mutmut 2.5 splits its `--runner` option on whitespace and
runs it without a shell, so the test command of each target lives in a script. The script runs only the tests of
that module, which keeps every mutant to a few seconds.

## The gate

`tools/audit_mutation_survivors.py` runs the targets and compares the outcome with the ceiling.

**It fails when:**

- the tool cannot run;
- a mutant is left untested or skipped;
- the number of mutants differs from the record;
- survivors or timeouts rise above the ceiling;
- a count falls below the ceiling without the ceiling being lowered.

A run that tests nothing therefore fails instead of looking clean.

**What it never touches:** mutmut rewrites the module on disk, so the gate exports the committed tree of `HEAD` into
a directory of its own and mutates only that copy. The working tree is never changed.

**Timeouts:** a timed-out mutant is applied again and its tests run once under a fixed limit, because the tool's own
limit depends on how busy the machine is.

**`--self-check`** comes first in the workflow. It writes a two-module repository with a known outcome: one module
guarded by a test that checks its result, the other by a test that only imports it. It runs the real tool on both,
and fails unless every mutant of the first is killed and every mutant of the second survives.

The workflow `.github/workflows/mutation-testing.yml` runs:

- every Monday;
- on manual dispatch;
- on every change to the gate, its ceiling, its lock, the targets or their tests.

The gate's own logic is tested in every test shard without the tool (`tests/test_tools/test_audit_mutation_survivors.py`).

## Updating the ceiling

```bash
python -m pip install --require-hashes -r requirements/ci-deps.txt -r requirements/ci-test.txt
python -m pip install --require-hashes -r requirements/ci-mutation.txt
python tools/audit_mutation_survivors.py --self-check
python tools/audit_mutation_survivors.py                 # compare with the ceiling
python tools/audit_mutation_survivors.py --lower         # after new tests kill survivors
python tools/audit_mutation_survivors.py --rebaseline    # after a target module or the tool release changed
```

- `--lower` only accepts a complete run whose counts fell; it never admits a new survivor.
- `--rebaseline` records a new measurement and keeps the previous one in the ceiling's history.
- `--report FILE` writes the mutant identifiers per target and status, for `mutmut show`.

A recorded survivor is not classified. It may be an equivalent mutant, one that cannot change behaviour, or a real
gap in the tests. Each one needs a look before a test is written for it.

## Classified survivors

### `pid-controller`

The 15 first survivors fell into three groups.

- **Seven message mutants.** These wrapped an error text in `XX…XX`. The tests matched the text with a
  substring search, so the mutants passed. The tests now anchor each message (`^…$`), which pins the public error
  text.
- **Seven boundary mutants.** No test exercised these boundaries. New tests cover each one:
  - equal output limits pin the output;
  - a fractional slew limit is valid;
  - the slew limit measures the change from the last output;
  - a change equal to the slew limit passes unmodified, bit for bit;
  - a small same-direction clamp still freezes the integral;
  - a reset clears both the integral and the derivative memory.
- **One equivalent mutant.** It replaces `and` with `or` in the first finiteness check of `step`. The check can
  only fail when the derivative difference or the candidate sum overflows. Either overflow makes
  `kp*e + ki*Σe + kd*Δe` non-finite, through `inf` or through `0*inf = nan`. The second check therefore raises
  the same `ValueError` before any state changes. No input tells the two programs apart, so the ceiling keeps this
  one survivor.

### `volt-second-core`

The 82 first survivors had no test checking these kinds of behaviour:

- **Exact values.** The constants, the µH and µΩ conversions, the Ejima flux, the resistive ramp integral, the
  flat-top duration, its 1 µA floor and the ramp shape.
- **The domain refusal of each input, with its exact message.** Many inputs were refused by a later check under a
  different name, so the checks themselves were never exercised.
- **The overflow and underflow refusals.**

`tests/test_volt_second_core_contract.py` checks each of these. It reaches the profile validators through the public
bootstrap-current proxy. These tests kill 71 survivors. The 11 left are equivalent:

- **Unused defaults.** The default `minimum=1` of `_positive_int` and the default `nonnegative=False` of
  `_finite_profile`. No caller relies on either: every call passes `minimum=2`, `positive=True` or
  `nonnegative=True`, and a positive check fires before a nonnegative one.
- **A dead half-condition.** `rho[0] < 0.0` in the radial-grid check runs after the nonnegative profile check, so
  neither it nor its `rho[1]` mutant can be reached.
- **Result guards that validated inputs make unreachable.** The `nonnegative` flags on the inductive flux, the
  resistive ramp flux, the Ejima flux, the consumed flux and the flat-top duration fall in this group. Each is a
  product, sum or quotient of inputs already checked to be nonnegative, or positive, so it is never negative.
- **The driven-current guards.** Its name and its `positive` flag cannot be reached either. `max(…, 1e-6)` is
  positive, and any overflow of `(I_p − I_bs) · 10⁶` is refused earlier by the inductive-flux check on the larger
  `I_p · 10⁶`.
- **The flat-top `ramp_flux` flag.** `remaining_flux` repeats the same check, with the same message, before any
  result is formed.

### `halo-current-model`

The 72 first survivors changed the circuit or its integration: the vacuum permeability, the default geometry and
wall, the halo resistance, the halo and plasma inductances, the time-constant floor, the Euler update, the
current floors, the unit scales, the TPF ratio and the wall force. Other survivors renamed an input in its
refusal. No test compared the outputs with the documented circuit.

`tests/test_halo_current_contract.py` now compares the model with an independent transcription of that circuit
and its Euler step. The comparison covers six cases:

- the ITER default case;
- a stiff wall, whose halo current overshoots to the zero floor;
- a quench faster than the step, whose plasma current reaches the zero floor;
- a vanishing resistance, which reaches the time-constant floor;
- a vanishing inductance, which reaches the inductance floor;
- an uneven final step.

The file also checks the defaults, the inclusive boundaries and every refusal message. These tests kill 71
survivors. The one left is equivalent: `peak_tpf_product` falls back to a constant when the trace is empty. The trace
is never empty, because the step count is the ceiling of a positive duration over a positive step, so it is at
least one.
