# Hidden covariance and scrambled input points

## Higher-accuracy covariance (HC)

We use the notation of article Section 3.3. For a pair of distinct units, let $\rho=\Sigma_{ij}/(s_i s_j)$ for positive
$s_i,s_j$, clipped to $[-1,1]$, and $q=\sqrt{(1-\rho)(1+\rho)}$.
Put $d_i=t_i-\rho t_j$, $d_j=t_j-\rho t_i$,
$G_i=\Phi(d_i/q)$, $G_j=\Phi(d_j/q)$ and
$p_{ij}=\Phi_2(t_i,t_j;\rho)$, the joint opening probability. For $q>0$
we evaluate the bivariate Gaussian product moment as

$$
\begin{aligned}
 \mathrm{E}[a_i a_j]={}&(\mu_i\mu_j+\Sigma_{ij})p_{ij}
 +\mu_i s_j\phi(t_j)G_i+\mu_j s_i\phi(t_i)G_j\\
 &+s_i s_j q\phi(t_i)\phi(d_j/q).
\end{aligned}
$$

We compute each upper-triangular entry once and copy it by symmetry. We use
Price's theorem as in article Section 3.3, with $p_{ij}$ for the
off-diagonal derivative. The derivative of the product moment with respect to
$\mu_i$ uses $\mathrm{E}[\mathbf 1_{\{h_i>0\}}a_j]$. Its derivative with
respect to $\Sigma_{ii}$ uses
$\phi(t_i)\mathrm{E}[a_j\mid h_i=0]/(2s_i)$.
We also differentiate the subtracted product of marginal means.

We use `scipy.special.owens_t` (SciPy 1.18.1) to evaluate
$\Phi_2$ via Owen's $T$ function in double precision. At zero thresholds
we take continuous limits. Training uses no iterative quadrature. We bound
$p_{ij}$ by $\max(0,g_i+g_j-1)$ and $\min(g_i,g_j)$, using the lower
bound at $\rho=-1$ and the upper at $+1$. At $q=0$ the last term vanishes
and we use $G_i=1/2$ for $|d_i|<10^{-13}$, otherwise
$G_i=\mathbf 1_{\{d_i>0\}}$, and likewise for $j$. We truncate negative
variances from rounding to zero. A zero-variance unit follows
article Section 3.3, with a zero density term in the derivative.
These conventions do not assume differentiability at singularities.

For a numerical check we integrated the conditional mean of one rectified unit
over the positive region of the other, up to a standardized value of 12
(absolute and relative tolerances $10^{-13}$). For two noncentral unit-variance
inputs at $\rho=\pm1,\ \pm(1-10^{-8}),\ \pm(1-10^{-12})$, all six absolute
covariance differences were below $10^{-12}$. Supplementary Section 10
reports checks on the training runs.

## Matched sampling schemes

MC64 and RQMC64 use the diagonal matrix of
784 pixel standard deviations in pixel order for $\mathsf P$. For $\mathsf F$,
column $k$ of $A$ is $(x_k-c)/\sqrt{1000}$ in training-image order.
We keep all 1,000 coordinates, including redundant directions, without a ridge.
MC64 uses independent standard normal coordinates. RQMC64 uses a fresh
30-bit scrambled Sobol generator at each step (SciPy 1.18.1,
`random_base2` with $m=6$). We move only the grid endpoints 0 and 1
to $2^{-31}$ and $1-2^{-31}$ before applying `ndtri`.
We leave the resulting images unclipped. NumPy 2.5.5 PCG64 streams for the new
samplers separate training, evaluation and timing.
