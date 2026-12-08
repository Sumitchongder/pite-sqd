# Deviations from the research plan (fixed 2026-12-06)

Every change after the plan was fixed, in the order it was made. "Before results" says whether any result
of the affected system existed when the decision was taken. Full reasons are in `docs/research_plan.md`.

| # | date | scope | change | reason | before results? | effect on reported numbers |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-07 | hubbard14_u4 | shot budgets capped at 1e5 (plan: 1e6) | settings with 1e6 budgets did not finish in 17 h; 5-day partition limit | yes (no 28-qubit result) | targets not reached by 1e5 are "not reached" rather than a number |
| 2 | 2026-12-07 | hubbard14_u4, n2_eq_32q | lower spectral bound from the known ground energy (padded by 5% of the width) instead of a second Lanczos run | hours of single-node time | yes | SKQD time step and PITE x rescaled by a few percent; 20/24-qubit runs unchanged |
| 3 | 2026-12-07 | hubbard10_u8, hubbard14_u4, n2_r240_24q | LUCJ from MP2 amplitudes, PITE centre = MP2 energy | CCSD did not converge (fallback pre-specified in the plan) | yes | none beyond the pre-specified rule |
| 4 | 2026-12-07 | all Hubbard systems | SQD energies from an exact block solver instead of `solve_fermion` | `solve_fermion` can return the lowest state of one uncoupled block (too-high energies in 1.0% and 2.7% of hubbard10_u4/u8 subspaces, mostly at 100-316 shots); too slow at 28 qubits | no for hubbard10 (rerun), yes for hubbard14 | hubbard10 shots-to-target tables unchanged; molecules checked separately (`scripts/check_sqd_solver.py`) |
| 5 | 2026-12-08 | all systems | errors floored at 1e-9 Ha before log-log interpolation | an exactly-zero error turned the interpolation into a step to the next budget (hubbard10_u4 kill ratio 0.506 -> 1.56 artifact) | no | restores hubbard10_u4 to 0.506; sensitivity table for floors 1e-12..1e-6, linear interpolation and no interpolation |
| 6 | 2026-12-08 | N2 | bond-length scan (4 extra geometries) | secondary analysis, hypotheses fixed in `docs/research_plan.md` before running | yes (for the new geometries) | new results only; the kill test is unchanged |
| 7 | 2026-12-08 | all | mechanism and gate-cost analyses | secondary analyses, defined before running | n/a (use existing data) | reported next to, not instead of, the equal-shot results |
