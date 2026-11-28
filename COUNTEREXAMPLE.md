# Scalar construction and cost calculation

The horizon is $N=1$. The plant is $x^+=2x+(1+\eta)u+d$, the stage cost is $4x^2/5+u^2$, and the terminal cost is $4x^2$. Use input interval $[-4,4]$, terminal interval $[-2,2]$, and initial state $0$. Independently at each step, each of $\eta$ and $d$ has values $-1/4,0,1/4$ with probabilities $1/4,1/2,1/4$. Both means vanish and both variances are $t=1/32$.

The terminal feedback $-8x/5$ satisfies nominal terminal decrease with equality and makes the terminal interval robustly invariant. The SMPC parameterization $\pi(x,v)=\operatorname{clip}_{[-4,4]}(-8x/5+v)$ with $v\in[-10,10]$ covers every input in $[-4,4]$ for every feasible state, since feasibility implies $|x|\le3$. On the terminal interval the nominal and stochastic quadratic objectives have unconstrained minimizers $u=-k_nx$ and $u=-k_sx$, with $k_n=8/5$ and $k_s=64/41$. Both inputs satisfy the respective terminal constraints for all $x$ in that interval. The worst next-state magnitudes over all disturbances are $37/20$ and $313/164$, strictly below $2$. The actual closed loops stay in the terminal interval.

Independence gives a scalar recursion for $M_j=\mathbb E[x_j^2]$:

$$
M_{j+1}=\bigl((2-k)^2+tk^2\bigr)M_j+t.
$$

Both coefficients are strictly smaller than one. The limiting expected stage cost is $t(4/5+k^2)/(1-(2-k)^2-tk^2)$. The nominal and stochastic limits are $21/152$ and $6801/49160$, giving $J_s-J_n=87/467020>0$.

For the family with outcomes $-e,0,e$ and $0<e\le1/4$, put $t=e^2/2$ and $k_s=8/(5+4t)$. The same robust feasibility estimates apply. Direct substitution gives

$$
\frac{J_s-J_n}{t}=
\frac{1024t^2(11-4t)}{5(21-64t)(21-56t-48t^2)}>0.
$$

The mechanism uses input-dependent multiplicative noise and a common deterministic terminal cost. The fixed-instance arithmetic check is reproducible. [Original conjecture](SOURCES.md)
