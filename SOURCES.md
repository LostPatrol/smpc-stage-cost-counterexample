# Sources and exact target

Robert D. McAllister and James B. Rawlings, *The Stochastic Robustness of Nominal and Stochastic Model Predictive Control*, IEEE Transactions on Automatic Control 68(10) (2023), 5810–5822. [Original article, p. 5818](https://par.nsf.gov/servlets/purl/10471257#page=9) · [Journal DOI](https://doi.org/10.1109/TAC.2022.3226712)

**Conjecture 21** compares the limiting expected stage costs with shared model, costs, input and terminal constraints, and disturbance law and support. It quantifies over initial states feasible for SMPC. In equivalent notation its claimed inequality is

$$
\lim_{k\to\infty}\mathbb E[\ell(x^s_k,\kappa^s(x^s_k))]
\le
\lim_{k\to\infty}\mathbb E[\ell(x_k,\kappa(x_k))].
$$

The original qualification is “if these limits exist”. The two controllers are defined in Eqs. (12) and (15). See [the construction](COUNTEREXAMPLE.md).

The corresponding statement is **Conjecture 3.22** in McAllister's 2022 dissertation. The dissertation's counterexamples to 3.21 concern expected state norm. [Original dissertation, §3.7](https://sites.engineering.ucsb.edu/~jbraw/jbrweb-archives/theses/mcallister.pdf)
