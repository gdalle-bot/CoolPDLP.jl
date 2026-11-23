# CoolPDLP.jl: closing the gap to cuPDLPx (tiers 1 and 2)

## Context

CoolPDLP is the original averaged PDLP (Ruiz + Pock-Chambolle, fixed step, KKT-error restarts, smoothed primal weight).
cuPDLPx is ahead on convergence speed (tier 1) and on robustness as a general LP solver (tier 2).
This plan covers the eight features of those tiers as a stack of small PRs. Each subplan was attacked by a separate reviewer agent; their confirmed findings are folded in below.

Sources read: cuPDLPx at commit [`d08149d`](https://github.com/MIT-Lu-Lab/cuPDLPx/tree/d08149d9c69e434d24ceb9f4d19410c4a9145640), [arXiv:2507.14051](https://arxiv.org/abs/2507.14051), and by the reviewers parts of [arXiv:2407.16144](https://arxiv.org/abs/2407.16144) and [arXiv:2501.07018](https://arxiv.org/abs/2501.07018) (algorithm 4, appendix D). Nothing in this plan has been run.

### Facts that shape the plan

- **Overlap with open drafts by klamike**, all opened 2026-11-22 and none reviewed by him yet: #198 (geometric mean, bound/objective rescaling, Curtis-Reid), #196 (absolute tolerance, `:L2`/`:Linf`), #195 (Lanczos spectral norm, on which you requested changes). Your request there to split the parameter structs into traced and non-traced will move the fields I add. Presolve is draft #144.
- So the plan depends on **contracts**, not on those PRs landing as they are, and the PRs that need none of them go first.
- All work starts from `upstream/main`: this worktree branch carries the commit of rejected PR #192 and is behind main (`time_limit` has since moved to `GenericParameters`).
- Constraints on every change: `@stable` type stability, Reactant traceability (`@trace` loops, `ifelse`, no allocation in `solve!`, new parameter fields classified in the extension), batching through `BatchedNumber` and `!!` functions, `A` only `mul!`-able (#191), no implicit device moves (#192), `T`-typed constants (Float32, Metal).

## PR stack

| # | PR | Needs | Size |
|---|---|---|---|
| 1 | Warm start in the MOI wrapper | – | S |
| 2 | Reflected Halpern variant, fixed-point restarts | – | L |
| 3 | PID primal weight | 2 | S |
| 4 | Benchmark script (Netlib, pass-limited) | 2 | S |
| 5 | Scaling and step-size defaults for the Halpern variant | 2, scaling and norm contracts | S |
| 6 | Per-term tolerances | #196 or its successor | S |
| 7 | Infeasibility detection, non-batched | 2 | L |
| 8 | Infeasibility in MOI | 7 | M |
| 9 | Presolve interface + PaPILO (rework of #144) | – | L |
| 10 | PSLP extension | 9, PSLP.jl registered | M |
| 11 | Halpern variant as MOI default | 2–5, 8, benchmark | XS |
| 12 | Feasibility polishing | 2, 3, 6, 7 | M |

## Feature 1 — Reflected Halpern PDHG with fixed-point restarts (PR 2, #147)

**Idea.** Replace averaging by Halpern anchoring: each iterate is pulled back towards the point `z⁰` of the last restart. With `T` the PDHG operator, `k = inner + 1` and reflection coefficient `γ` (cuPDLPx's form, default 1):

`z ← k/(k+1) · (z + 2γ(T(z) − z)) + 1/(k+1) · z⁰`.

Restarts use the fixed-point error `r = sqrt(max(0, ω‖Δx‖² + ‖Δy‖²/ω + 2η Δxᵀ(AᵀΔy)))`, `Δ = T(z) − z`, i.e. the norm of `Δ` in the PDHG metric `[[I/τ, Aᵀ],[A, I/σ]]`. It costs one extra `Aᵀ` product per check, against four KKT evaluations today. The clamp is needed because the metric is indefinite when `‖A‖` is underestimated.
The reviewer checked the index, the sign of the cross term and the defaults against the cuPDLPx kernels.

**API.** Exported `HPDLP(...)` (placeholder name) for `Algorithm{:HPDLP}`; `PDHG` and `PDLP` keep their behaviour. Variant defaults (`necessary_decay = 0.5`, `check_every = 200`) are applied for `Algorithm{:HPDLP}(...)` too, not only in the shortcut. `reflection_coefficient` joins the step-size parameters.

**Code.**
- `src/algorithms/hpdlp.jl` (new):
  - `HPDLPState`: `sol` (`z`), `sol_anchor` (`z⁰`), `sol_pdhg` (`T(z)`), `step_sizes`, `scratch`, `iteration`, `restart_stats`, `stats`.
  - Two step methods selected statically (`Val`), since the first and last step of a window already sit outside the `@trace for`:
    - minor step: `Aᵀy` in `scratch.x`, reflected point in `scratch.z`, in-place combination; `sol_pdhg` is not written;
    - major step: PDHG phase writing `sol_pdhg`, then `fixed_point_error!!` (`scratch.x = xp − x`, `scratch.y = yp − y`, `mul!(scratch.z, At, scratch.y)`, reductions with `colsum!!` into `b1`, `b2`), then the combination.
  - `solve!`: window = major step when `inner == 0` (sets `err_initial`), minor steps, major step, `termination_check!`, `restart_check!`, `restart!`. `check_every = 1` handled by a static branch.
  - `restart!`, in this order: primal weight update on `sol_pdhg − sol_anchor`; `sol_anchor ← sol_pdhg`; `sol ← sol_pdhg`; `err_last ← Inf`; `add_outer!`.
- `src/components/restart.jl`: `FixedPointRestartStats` (`err`, `err_initial`, `err_last`) and its `should_restart`: sufficient `err ≤ 0.2·err_initial`; necessary `err ≤ 0.5·err_initial` and `err > err_last`; artificial `inner ≥ 0.36·total` (which also forces a restart at the first check).
- `src/algorithms/common.jl`: `output_solution(state) = state.sol`, overridden to `sol_pdhg`, used by `termination_check!`, `get_solution` and `try_solve_noconstraints!`.
- Halpern weight as `T(k)/T(k+1)`.

**Tests.** Three steps and one post-restart step against a dense reference with `γ ≠ 1`; `r²` against an independently built metric, including the indefinite case; ω changes after a restart; loop-versus-reference for `check_every ∈ (1, 2, 7)`; `should_restart` cases. `HPDLP` added to the Netlib-vs-HiGHS, batching, allocation and Reactant test loops. New section in `docs/src/math.md`.

## Feature 2 — PID primal weight (PR 3, #148)

**Idea.** At each restart, steer `log ω` towards balance between primal and dual movement. With `Δx, Δy` the movement since the anchor (scaled space, ℓ2) and `e = log(‖Δy‖/‖Δx‖) − log ω`:

`S ← 0.3·S + e`, `ω ← ω·exp(Kp·e + Ki·S + Kd·(e − e_last))`, with `Kp = 0.99, Ki = 0.01, Kd = 0`.

This matches the cuPDLPx code (the 0.3 decay is not in the paper). The current rule is the special case `Kp = θ = 0.5, Ki = Kd = 0`, so the change is mostly "jump to the ratio" plus a small integral term: the gain is an empirical question for PR 4.

**Safeguard.** cuPDLPx resets ω to the best weight seen when the movements or the ratio of relative residuals are out of range. Copied as is, ω never adapts when a residual is exactly zero, which in CoolPDLP is the case of the dual residual whenever every variable is boxed. I gate only on the movement guards, and use the residual ratio only to choose the best weight.

**Code.** `src/components/step_size.jl`: nested `PrimalWeightParameters` (gains, integral decay, an `enabled` switch) inside the step-size parameters; `PIDState` (`error_sum`, `error_last`, `ω_best`, `balance_best`) in `HPDLPState` with its `instance` method; `pid_primal_weight_update!!` selecting every state field with `ifelse`. `ω_best` is the weight in force when the residuals were measured. Initial ω: 1 with bound/objective rescaling, `primal_weight_init` otherwise, set in `HPDLP`'s own `initialize`.

**Tests.** Hand-computed update; `Δ = 0` and zero residuals (no NaN); an all-boxed LP where ω must move; Float32; batched equals single.

## Benchmark (PR 4)

`benchmark/netlib.jl`: all Netlib instances, CPU, pass limit only (no time limit), HiGHS reference, reporting solved count and shifted geometric mean of KKT passes over instances solved by both sides, counting the products spent in checks. Runs: `PDLP` vs `HPDLP` with identical scaling and step constant, then one factor at a time (PID, scaling, 0.998). It is evidence for PR 11, not a CI gate. MIPLIB relaxations run on the ENPC cluster through Slurm.

## Feature 4 — Scaling and step size (PR 5)

- cuPDLPx: geometric mean ×12, Ruiz ×10, Pock-Chambolle `α = 1`, then bound/objective rescaling, ω = 1. #198 implements these stages but leaves them off and makes Curtis-Reid the `PDLP` default. PR 5 sets, for `HPDLP` only: geometric mean 12, bound/objective rescaling on with the sum-of-squares bound norm, Curtis-Reid off.
- Step size `0.998/‖A‖` for `HPDLP`. This needs a spectral norm routine with a relative tolerance, an upper estimate, and no throw on non-convergence. If #195 or its `svdl` replacement provides it, I use it; otherwise PR 5 includes that minimal change to `spectral_norm`.
- If #198 stalls, the scaling half of PR 5 waits; the rest of the stack does not.
- Active-set boost: not planned. It is on by default in cuPDLPx, acts only once residuals are below 1e-4 (it raises the step at restarts using the norm of the active submatrix), and is in no paper. Comparisons with cuPDLPx should be run with it off.
- The two scales of #198 must be honoured by features 5 and 6 (noted there).

## Feature 7 — Finer termination criteria (PR 6, #17)

- Six concrete fields in the termination parameters: absolute and relative tolerance for each of primal, dual, gap. Keywords: `termination_reltol`, `termination_abstol`, and six optional per-term ones, with precedence `X_reltol = something(X_reltol, termination_reltol)` and `X_abstol = something(X_abstol, termination_abstol, X_reltol)`. `nothing` appears only in keywords.
- The test is a conjunction of three per-term booleans, not a max of margins, so an infinite tolerance disables a term without producing `Inf·0 = NaN`.
- `relative(err)` stays the tolerance-free maximum; `KKTErrors` is unchanged.
- Preferably folded into #196 rather than stacked on it; to be agreed with klamike.
- Not claimed: identity with cuPDLPx (its `‖b‖` and dual objective differ), nor a fix for the false convergences of #137/#140, whose points pass all three criteria. The `e226` case looks like an objective-constant issue and should be rechecked first.
- Callbacks from #17 are out of scope.

**Tests.** Each term failing alone; the precedence table; infinite tolerance with zero scale; both norms; Float32; batched; defaults give the same decisions as main; raw MOI attributes; Reactant field classification.

## Feature 5 — Infeasibility and unboundedness detection (PRs 7–8, #145, #107)

**Idea.** On an infeasible or unbounded LP, `T(z) − z` and `(T(z) − z⁰)` converge to a certificate direction. At each check both candidates are tested, in original units:
- **dual ray** `y` (primal infeasible): project on the sign cone of the rows, set `r = −Aᵀy`, reduced-cost part `ρ = proj_multiplier(r, lv, uv)`. Certificate if `Ω = lcᵀy⁺ − ucᵀy⁻ + lvᵀρ⁺ − uvᵀρ⁻ > 0` with margin `Ω ≥ δ·Σ|terms|`, and `‖r − ρ‖∞ / Ω ≤ ε`;
- **primal ray** `d` (dual infeasible): project on the recession cone of the variable bounds. Certificate if `cᵀd < 0` with the same margin, and `‖A d − proj(A d)‖∞ / |cᵀd| ≤ ε`, the projection being on the recession cone of the rows.

The relative test is that of arXiv:2501.07018 appendix D (it needs no `|A|`, unlike cuPDLPx's); the margin `δ = 1e-8` is cuPDLPx's and prevents false positives on all-boxed problems. Default `ε = 1e-9`, `0` disables. In Float32 it will rarely trigger.

**PR 7, core, non-batched.** Detection is off for batched problems, which behave as today. A batch mixing statuses needs per-instance status and latching, and one infeasible instance would starve the shared restart decision: that belongs with #108/#139.
- `src/components/infeasibility.jl` (new): `infeasibility_errors!`, a `colmaxabs!!` helper in `src/utils/linalg.jl`, `infeasibility_tol` and `infeasibility_margin` in the termination parameters.
- `HPDLPState` gets a persistent `ray::PrimalDualSolution`, filled in the last step of the window; the winning ray is normalised to `‖·‖∞ = 1` and returned unscaled (`D2`, `D1` and the scales of #198).
- `set_termination_status!!`: `OPTIMAL > INFEASIBLE > DUAL_INFEASIBLE > limits`.
- `try_solve_noconstraints!`: `INFEASIBLE` for an empty box, `DUAL_INFEASIBLE` with `d = −sign(c)` on infinite sides.
- `PDLP` and `PDHG` do not detect.

**PR 8, MOI.** Certificate statuses and values per MOI's rules: reduced costs of a ray from `proj_multiplier(−Aᵀy)`, objective values of a ray without the constant. Remove the `INFEASIBLE` exclusions and run the suite with `algorithm => HPDLP`; the lowercase `test_infeasible_*`/`test_unbounded_*` tests start running.

**Tests.** Tiny LPs with known certificates, including infeasibility through a variable bound and an all-boxed feasible LP that must not be flagged; no Netlib instance flagged; `neos-4413714-turia` offline.

## Feature 8 — Warm start through JuMP (PR 1)

- `src/MOI_wrapper.jl`: `supports` for `VariablePrimalStart` and for `ConstraintDualStart` on affine constraints only. No new `Optimizer` field: `optimize!` reads the starts from the cache once the row map exists, as SCS.jl does, with missing or non-finite entries set to 0, and calls `solve(milp, sol, algo)`. The map is the identity in both senses. Starts on bound duals are dropped by MOI itself.
- `src/algorithms/common.jl`: project the start (`clamp` on `x`, sign cone on `y`) in `preprocess`, so the core API benefits and the Halpern anchor is valid; test termination on the start before the first window.
- The wrapper does not move the start across devices.
- With a presolver, the start is dropped with a warning (cuPDLPx's behaviour).
- Test: solve at `1e-6`; re-solve at `1e-4` from that solution with `max_kkt_passes = check_every` and get `OPTIMAL`, while the cold solve under the same limit gets `ITERATION_LIMIT`; same for a max problem.

## Feature 3 — Presolve (PRs 9–10, #10)

The reviewer's reading of #144 changes my assessment: it is a rework, not a rebase.
- The bot's own benchmark on the PR (18 Netlib instances) found the postsolved point missing the tolerance on 11 and more KKT passes on 8; `boeing2` ends with error 0.88 even when the reduced problem is solved to `1e-8`, unexplained.
- The interface has no way to say "the presolver proved infeasibility" and does not charge presolve time to the time limit.
- `src/algorithms/common.jl` has moved under it.

**PR 9.** Rework #144: `presolve` returns a status; add `INFEASIBLE_OR_UNBOUNDED`; thread `starting_time`; grade the postsolved point with the shared termination predicate on CPU; `ALMOST_OPTIMAL` only within a stated factor of the tolerance, otherwise a non-optimal status, with primal and dual result statuses set separately in MOI. Not for batched problems. PaPILO lands as experimental. Gate: `boeing2` explained, and a test that postsolving an exact HiGHS solution of the reduced problem gives KKT ≤ 1e-7 on the original for Netlib.

**PR 10.** PSLP extension: in-memory CSR in exactly CoolPDLP's form, a status enum, postsolve of `x, y, z`, a primal start map. Blocked today: PSLP.jl has no licence, an unregistered jll built for one platform, and binds an old PSLP version.

## Feature 6 — Feasibility polishing (PR 12, #146)

Last, because cuPDLPx ships it off by default and it only pays off in one regime: a loose gap tolerance with a tight feasibility tolerance.

**Idea.** When the main solve stops with the gap tolerance met, run two one-sided solves from the current point (cuPDLPx's single pass; the paper interleaves them with the main iterations):
- primal: `c = 0`, start `(x, 0)`, stop on the primal residual;
- dual: finite bounds set to 0, start `(0, y)`, stop on the dual residual. The reviewer checked that this is the paper's problem and that its dual residual equals the original's.

**Code.** `src/problems/modify.jl`: the two builders, sharing `A`, `At`, `D1`, `D2` and the scales of #198. `src/algorithms/polish.jl`: reuses the main state's step size, buffers, clock and pass counter; ω from the main solve; PID and infeasibility detection off; a dedicated one-residual stopping test. Each side is kept only if its polish succeeded, and the pair only if the KKT errors on the original problem still meet the gap tolerance; otherwise the main solution and status are restored. A limit status is never upgraded. Not reachable from a Reactant-compiled `solve!`.

**Tests.** Builders; a main solve stopped early with residuals above tolerance, then polished residuals below it; rejection path; pass accounting.

## Decisions for you

1. **New variant** `HPDLP` next to `PDLP`, default switched only in PR 11. The name is yours to choose.
2. **klamike's drafts.** I depend on contracts and can supply the minimal spectral-norm change myself; per-term tolerances are better folded into #196. I have not contacted him.
3. **Infeasibility is non-batched first.** Per-instance status goes with #108.
4. **PID safeguard** deviates from cuPDLPx (no residual-ratio gate).
5. **Presolve.** Rework #144 with PaPILO as experimental and aim for PSLP, or wait for PSLP.jl and skip PaPILO.
6. **Polishing** is last and one-pass; it could also be dropped from this round.

## Verification

- Each PR: `Core`, `MOI`, `Perf` and `Reactant` test groups, Runic, docs build.
- Convergence: the PR 4 benchmark after PRs 2, 3 and 5.
- Infeasibility: MOI suite with the exclusions removed; no false positive on Netlib.
