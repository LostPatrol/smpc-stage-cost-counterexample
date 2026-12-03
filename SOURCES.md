# Sources and exact target

Robert D. McAllister and James B. Rawlings, *The Stochastic Robustness of Nominal and Stochastic Model Predictive Control*, IEEE Transactions on Automatic Control 68(10) (2023), 5810–5822. [Original article, p. 5818](https://par.nsf.gov/servlets/purl/10471257#page=9) · [Journal DOI](https://doi.org/10.1109/TAC.2022.3226712)

**Conjecture 21** begins with the following shared-data and feasibility conditions (typeset from p. 5818).

> Let $f(\cdot)$, $\ell(\cdot)$, $V_f(\cdot)$, $U$, $X_f$, $\mu(\cdot)$, and $W$ be the same for nominal MPC and SMPC. For any $x\in X^s$,

Here $X^s$ is the feasible set for SMPC. In equivalent trajectory notation the conjectured inequality is

$$
\lim_{k\to\infty}\mathbb E[\ell(x^s_k,\kappa^s(x^s_k))]
\le
\lim_{k\to\infty}\mathbb E[\ell(x_k,\kappa(x_k))].
$$

The original qualification is “if these limits exist”. The two controllers are defined in Eqs. (12) and (15). See [the construction](manuscript/manuscript.pdf).

The corresponding statement is **Conjecture 3.22** in McAllister's 2022 dissertation. The dissertation's counterexamples to 3.21 concern expected state norm. [Original dissertation, §3.7](https://sites.engineering.ucsb.edu/~jbraw/jbrweb-archives/theses/mcallister.pdf)
