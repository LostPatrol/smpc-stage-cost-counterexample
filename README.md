# A Scalar Counterexample to a Stochastic MPC Cost Comparison

Research by LostPatrol.

This scalar, one-step example compares nominal MPC and stochastic MPC with the same plant, stage and terminal costs, constraints, and disturbance law. It reverses the inequality about limiting expected stage costs in McAllister–Rawlings Conjecture 21. The exact limiting costs are $21/152$ and $6801/49160$, respectively, a strict difference of $87/467020$.

The construction uses nine disturbance outcomes and exact second-moment recurrences. The arithmetic verifier reproduces the fixed instance. The analytic note also gives a small-disturbance family, with independent proof review pending.

[Construction](COUNTEREXAMPLE.md) · [Original conjecture and references](SOURCES.md)

## Reproduce

Use Python 3.13. The script uses standard-library rational arithmetic.

```powershell
python verify_smpc.py
```

## Citation and evidence

The Windows run reproduced both feedback gains, the robust next-state bounds, and the exact positive cost difference.

Use the immutable release and [CITATION.cff](CITATION.cff) to cite this snapshot. Original materials in this repository are available under the [MIT License](LICENSE). Source excerpts in [SOURCES.md](SOURCES.md) retain their original attribution.

[research-commitment.sha256](research-commitment.sha256) records the SHA-256 digest of a retained research manifest. The manifest contains one UTF-8 LF-terminated entry per selected file, with its SHA-256 and relative path separated by two spaces. To verify a later disclosure, compare the supplied manifest's hash with this release, then hash each supplied file and compare it with its manifest entry. A match links the disclosed bytes to the digest recorded at release.
