# Long-Run Cost Reversals and Baseline Repair in Stochastic MPC

Research by LostPatrol.

This scalar, one-step example compares nominal MPC and stochastic MPC with the same plant, stage and terminal costs, constraints, and disturbance law. It reverses the inequality about limiting expected stage costs in McAllister–Rawlings Conjecture 21. The exact limiting costs are $21/152$ and $6801/49160$, respectively, a strict difference of $87/467020$.

The construction uses nine disturbance outcomes and exact second-moment recurrences. The arithmetic verifier reproduces the fixed instance. The analytic note also gives a small-disturbance family, with independent proof review pending.

[Construction](COUNTEREXAMPLE.md) · [Original conjecture and references](SOURCES.md)

## Extensions of the counterexample

- [Terminal mismatch and finite evaluation](performance/TERMINAL_MISMATCH.md) decomposes the true cost difference into terminal mismatch and predicted savings. It gives an exact threshold for the original scalar plant. One evaluation of the nominal baseline changes the stationary stage-cost gap from $87/467020$ to $-187/17817060$.
- [Shared terminal plans](performance/SHARED_TERMINAL_COMPATIBILITY.md) gives a two-step counterexample in which the exact baseline bias still leaves a positive cost gap. The tail plan uses one parameter across branches, which induces a conditional variance penalty.
- [Baseline suffix repair](performance/BASELINE_SUFFIX_REPAIR.md) extends the feasible plans by allowing an admissible nominal-policy suffix. Under its shift and evaluation hypotheses this gives expected and almost-sure time-average guarantees. The scalar and two-input examples also verify convergence of expected stage costs and strict margins uniform in the prediction horizon.
- [Hard-state-constrained example](performance/ROBUST_STATE_ORDERING.md) and [coupled clipped models](performance/COUPLED_HORIZON_ORDERING.md) give further exact examples with explicit feasibility and contraction hypotheses.

The original ranking concerns limiting expected stage costs. The general repair theorem concerns time averages, with separate convergence checks for examples stated in terms of stage-cost limits. The extensions are analytical research notes pending independent proof review. [Proof summary and prior work](performance/PROOF_AND_PRIOR_WORK.md)

## Reproduce

Use Python 3.13. The script uses standard-library rational arithmetic.

```powershell
python verify_smpc.py
python performance/verify_terminal_mismatch.py
python performance/verify_shared_terminal_compatibility.py
python performance/verify_baseline_suffix_repair.py
python performance/verify_robust_state_ordering.py
python performance/verify_coupled_horizon_ordering.py
```

All commands above use the standard library. The exact checks cover the stated model parameters, cost differences, and sufficient conditions. The analysis in the notes supplies the general and uniform-horizon conclusions.

## Citation and evidence

The Windows run reproduced both feedback gains, the robust next-state bounds, and the exact positive cost difference.

Use [v0.1.0](https://github.com/LostPatrol/smpc-stage-cost-counterexample/releases/tag/v0.1.0) and [CITATION.cff](CITATION.cff) for the original scalar counterexample. Cite the Git commit for the extensions and their verification scripts. Original materials in this repository are available under the [MIT License](LICENSE). Source excerpts in [SOURCES.md](SOURCES.md) retain their original attribution.

[research-commitment.sha256](research-commitment.sha256) records the original release's SHA-256 commitment. Compare the supplied manifest's hash with that release, then hash each supplied file and compare it with its manifest entry.
