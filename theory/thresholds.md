# Thresholds on a fixed graph

## Design and risk

Fix a loopless multigraph on $n$ nodes with $m>0$ comparisons and $c$ weak components, counting isolated nodes. Give each edge a reference orientation. The incidence matrix $B\in\mathbb R^{m\times n}$ has entries $+1,-1$ at its ordered endpoints. Its kernel consists of scores constant on each component. In its thin SVD $B=USV^\top$, the number of positive singular values is $q=n-c$. For node features $X_d\in\mathbb R^{n\times d}$, the linear head has edge design $A_d=BX_d=USG_d$, with $G_d=V^\top X_d$. The Gaussian results assume iid $N(0,1)$ entries of $X$ conditional on the graph. Each column of $G_d$ is then independently $N(0,I_q)$, even though two rows of $A_d$ can share a node. A nested scan uses the first $d$ columns of the same $X$.

Write $\ell(z,y)=\log(1+e^z)-yz$, $\sigma(z)=(1+e^{-z})^{-1}$, and fit

$$
\hat w_{\lambda,d}\in\arg\min_w
\left\{\frac1m\sum_{e=1}^{m}\ell((A_dw)_e,y_e)+\frac{\lambda}{2}\|w\|^2\right\}.
$$

At $\lambda=0$ we take the minimum-Euclidean-norm minimizer whenever a finite optimum exists. The null test compares two independent new Gaussian nodes, independently of training, with difference $x\sim N(0,2I_d)$ and win probability $1/2$. Write $R_0(w)=\mathbb E_x\ell(x^\top w,1/2)$ in nats per pair. An expectation over fitted heads additionally averages over the random training design.

## Interior targets and the incidence rank

**Theorem 3 (finite-sample soft-label law).** Fix $y\in[\eta,1-\eta]^m$, $0<\eta<1/2$. Random targets may be conditioned on if they are independent of $G_d$ given $B$. Set $\lambda=0$, let $\tilde z$ minimize the loss over $\operatorname{col}B$, and write $K=S^{-1}U^\top$, $a=K\tilde z$. For every positive integer $d$ the degrees of freedom are $\nu=|d-q|+1$.

* For $d\ge q$, $\hat w_{0,d}=G_d^+a$ almost surely. Conditional on $B,y$,

  $$
  \|\hat w_{0,d}\|^2\ \overset{\mathcal D}{=}\ \frac{\|a\|^2}{\chi^2_{d-q+1}}. \tag{1}
  $$

* For $d<q$, take the polar factorization $G_d=QW^{1/2}$ and let $b_Q$ minimize $\sum_e\ell((USQb)_e,y_e)$. Then $\hat w_{0,d}=W^{-1/2}b_Q$. Conditional on $B,y,Q$,

  $$
  \|\hat w_{0,d}\|^2\ \overset{\mathcal D}{=}\ \frac{\|b_Q\|^2}{\chi^2_{q-d+1}}. \tag{2}
  $$

If $a\ne0$, the expected new-pair null NLL is infinite precisely at $d=q$. The expected squared norm is infinite at the positive dimensions in $\{q-1,q,q+1\}$. On the right of the threshold, including $q$, $R_0(\hat w_{0,d})$ decreases in stochastic order with $d$. If $a=0$, the fitted head is zero at every capacity.

*Proof.* Interior targets give $\ell(z,y)\ge\eta|z|$ and strictly positive curvature. Each attainable logit subspace has a unique optimum, and $B^\top(\sigma(\tilde z)-y)=0$. Thus $a=0$ precisely when $B^\top(y-\tfrac12\mathbf1)=0$. For $d\ge q$, $G_d$ is onto almost surely, and reaching the tabular optimum is equivalent to $G_dw=a$. For $a\ne0$, rotate $a$ onto the first coordinate. The Schur complement of the other $q-1$ rows in $G_dG_d^\top$ is the squared length of the first Gaussian row projected off their span. It has $d-q+1$ degrees of freedom, proving (1).

For $d<q$, $Q$ is a Haar orthonormal frame independent of $W=G_d^\top G_d\sim\mathrm{Wishart}_d(I_d,q)$. Substitution of $b=W^{1/2}w$ gives the claimed optimizer. Fixing $Q$ fixes $b_Q$ before applying the same Schur complement in dimension $d$ with $q$ Gaussian samples. This gives (2). For $a\ne0$, its fixed coordinate vector lies outside $\operatorname{col}Q$ almost surely. The zero-gradient condition at $b=0$ would require the nonzero vector $SU^\top(y-\tfrac12\mathbf1)$ to be orthogonal to the Haar frame, also a null event. Comparing loss to its value at zero gives the uniform bound $\|b_Q\|\le m\log 2/(\eta s_q)$, where $s_q$ is the smallest positive singular value of $B$.

For $Z\sim N(0,2\|w\|^2)$ the identity $\ell(Z,1/2)=|Z|/2+\log(1+e^{-|Z|})$ yields

$$
\|w\|/\sqrt\pi\ \le R_0(w)\le\|w\|/\sqrt\pi+\log 2. \tag{3}
$$

Since $\ell(Z,1/2)=\log(2\cosh(Z/2))$, coupling $Z=\sqrt2\|w\|g$ for a common standard normal $g$ makes null NLL strictly increasing in the norm. The inverse moment $\mathbb E\chi_\nu^{-k}$ is finite exactly when $\nu>k$. The bounded, almost surely nonzero left numerator permits integration over $Q$. On the right one can couple successive denominators by adding a normal square. This proves the claims. $\square$

Each individual fit at $d=q$ has finite risk almost surely. The singularity concerns its expectation over training designs. The frame-dependent numerator leaves the shape of the underparameterized curve open. A realizable teacher illustrates the role of independence. If $y=\sigma(A_dw_*)$, the fitted head is the projection of $w_*$ onto $\operatorname{row}(A_d)$, with norm at most $\|w_*\|$ even at $d=q$. For independent Gaussian test differences with probabilities bounded away from 0 and 1, the same mean-divergence criterion follows from linear upper and lower tail bounds on $\ell$.

## Single votes and first recession

For binary $y$, orient the observed graph from winner to loser. Put $s=2y-\mathbf1$, $C_s=\{u\in\mathbb R^q\mid \operatorname{diag}(s)BV u\ge0\}$ and $L_d=\operatorname{col}(G_d)$. Call a direction *weakly improving* if all signed margins are nonnegative and at least one is positive. A *full* separator makes every margin positive. *Quasi-separation* means that a weakly improving direction exists and full separation is impossible. Let $T$ be the first positive integer $d$ with a weakly improving direction in the nested scan, with $T=\infty$ if there is none.

**Finite optimum and graph connectivity (A.1).** For every fixed feature matrix, the unregularized hard loss has a finite optimal logit if and only if $L_d\cap C_s=\{0\}$. When $\operatorname{rank}(BX_d)=q$, the full directed graph gives the following classification. A directed acyclic graph admits full separation. A graph with a directed cycle and at least one edge between distinct strongly connected components (SCCs) admits quasi-separation. If each weak component is strongly connected, the optimum is finite. The rank hypothesis holds almost surely for iid Gaussian features at $d\ge q$.

*Proof.* The map $BV$ is injective, so every nonzero point in the intersection improves some margin strictly. Moving along its ray strictly decreases the objective from any finite point. Conversely, an unbounded sequence of attainable logits in a bounded sublevel set has a subsequence whose normalized logits converge to a unit attainable direction. A negative signed entry would force an individual loss to diverge. An empty nonzero intersection thus implies coercivity and a unique optimal logit. The same argument for mixed votes imposes equality on all interior rows and weak improvement on boundary rows, with at least one strict gain.

Weak inequalities force scores to agree within each SCC. A topological ordering of the condensation graph realizes strict inequalities on every inter-SCC edge simultaneously, giving $\dim\operatorname{span} C_s=\#\mathrm{SCC}-c$ after removing component offsets. Full incidence rank makes every such score direction attainable. For a rank-deficient example, take the winning chain $1\to2\to3$ and feature rows $(0,0),(-1,0),(0,0)$. Here $d=q=2$, yet the signed margins are $w_1,-w_1$ and the loss is minimized at $w_1=0$. In any fixed design the intersection can be tested directly by the linear constraints $Dv\ge0$, $\mathbf1^\top Dv\ge1$, with $D=\operatorname{diag}(s)A_d$. $\square$ [Classical logistic separation](https://doi.org/10.1093/biomet/71.1.1) · Bong and Rinaldo (2022) on existence of the tabular estimator

**Theorem 1 (distribution of the separability width).** Fix the graph and a joint law for its votes, independent of the iid Gaussian student design. For $1\le d\le q$, let $v_k(C)$ be the probability that the projection of a standard Gaussian onto $C$ lies in the relative interior of a $k$-dimensional face. Out-of-range indices contribute zero. Then

$$
F(d)=\Pr(T\le d\mid B)
=2\,\mathbb E_{s\mid B}\sum_{j\ge0}v_{q-d+1+2j}(C_s). \tag{5}
$$

For $d\ge q$, $F(d)=1-\Pr(C_s=\{0\}\mid B)$. The lower median is the first dimension with $F(d)\ge1/2$, or infinity if none exists. On a subsampled grid one evaluates the same CDF at the scanned capacities. The censored mean is $\mathbb E\min(T,q+1)=1+\sum_{d=1}^q[1-F(d)]$.

*Proof.* Given the votes, $L_d$ is a Haar $d$-plane for $d\le q$. Nesting turns the first-hit event into intersection at $d$. For a nonzero pointed polyhedral cone the conic Crofton formula gives the sum in (5), including its factor of two. The zero cone contributes zero, and at $d=q$ the plane is the whole space. Average over directed graphs. In component-centered node coordinates the cone is a Cartesian product. Intrinsic-volume polynomials multiply because the dimensions of the Gaussian projection faces add. Averaging the factors separately requires independent component vote laws. $\square$ [Amelunxen & Lotz, Corollary 5.2 and product rule](https://doi.org/10.1007/s00454-017-9904-9)

The quantities in (5) can be estimated before observing training votes. Draw a joint orientation from its specified law, project Gaussian node scores onto its order cone, then count the connected components of the tight-edge graph, retaining isolated vertices. If this count is $b$, the projected face has dimension $b-c$ because each tight edge equates its endpoints. Repeating the draws estimates the face probabilities in (5).

For a forest with $m=q$ and iid fair signs, every subset of at most $d$ edge rows is almost surely independent after projection. Conditional on these rows, Cover's dichotomy count gives $F(d)=2^{1-m}\sum_{j=0}^{d-1}\binom{m-1}{j}$ for $1\le d\le m$. A weak separator can be perturbed to make its independent tight rows strict. For a triangle with three fair independent votes, a directed cycle occurs with probability $1/4$, giving $\Pr(T=\infty)=1/4$. If votes instead come from an independent uniform total ordering of the same three nodes, every edge is still marginally fair but $\Pr(T=\infty)=0$. Equation (5) needs the joint sign law. If votes depend on an included student direction, conditioning on the votes can change the plane law. The finite-sample result here specializes cone-intersection methods to repeated-node comparisons. [Homogeneous dichotomies](https://isl.stanford.edu/%7E%63%6F%76%65%72/papers/paper2.pdf) · [Logistic likelihood phase transition](https://arxiv.org/abs/1804.09753) · [Finite-sample separability](https://arxiv.org/abs/2404.12889)

