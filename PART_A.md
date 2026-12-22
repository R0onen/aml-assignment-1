# Part A - typed theory supplement

**Variant 3084: a = 3, b = 0, c = 8, d = 4.** This typed, AI-assisted supplement
was added at the student's request. The assignment requires personal handwritten
solutions for Part A and explicitly does not accept typed or AI-generated solutions.
This supplement does not change that assessment requirement.

## A1 - backpropagation through the 2-2-1 network

### Parameters and computational graph

Here d is even, so the target is **t = 1**. All vectors below are column vectors;
the two entries of b1 correspond to the two hidden neurons.

```text
x  = (0.3000, 0.0000)
W1 = [[0.5000, -0.8000], [0.4000, 0.3000]]
b1 = (0.1000, -0.1000)
w2 = (0.7000, -0.4000), b2 = 0.0500
u = W1 x + b1; h = tanh(u); z = w2^T h + b2
y = sigmoid(z); L = -t log(y) - (1-t) log(1-y)
```

![A1 computational graph](results/part_a_graph.png)

The graph includes four input-to-hidden weights, two hidden biases, two
hidden-to-output weights and one output bias: **nine trainable parameters**.

### Forward pass

```text
u1 = 0.5000(0.3000) - 0.8000(0.0000) + 0.1000 = 0.2500
u2 = 0.4000(0.3000) + 0.3000(0.0000) - 0.1000 = 0.0200
h1 = tanh(u1) = 0.2449
h2 = tanh(u2) = 0.0200
z  = 0.7000 h1 - 0.4000 h2 + 0.0500 = 0.2134
y  = 1 / (1 + exp(-z)) = 0.5532
L  = -log(y) = 0.5921
```

Calculations use full precision internally; displayed numerical answers are
rounded to four decimal places. In particular, rounded h or y is not substituted
back into later calculations.

### Backward pass and all nine parameter gradients

For binary cross-entropy, dL/dy = (y-t)/(y(1-y)), while dy/dz = y(1-y).
The product gives the output preactivation derivative, δ = dL/dz = y-t.
Use tanh'(u) = 1 - tanh(u)^2 at the hidden layer.

```text
δ = y - t = -0.4468
q1 = dL/du1 = δ w2[1] (1 - h1^2) = -0.2940
q2 = dL/du2 = δ w2[2] (1 - h2^2) = 0.1787
dL/dW1 = q x^T; dL/db1 = q
dL/dw2 = δ h;   dL/db2 = δ
```

The final column also shows the simultaneous SGD update with α = 0.5000:
each updated parameter is its original value minus α times its original gradient.

| Parameter | Original value | Loss gradient | After SGD |
|---|---|---|---|
| `W1[1,1]` | 0.5000 | -0.0882 | 0.5441 |
| `W1[1,2]` | -0.8000 | 0.0000 | -0.8000 |
| `W1[2,1]` | 0.4000 | 0.0536 | 0.3732 |
| `W1[2,2]` | 0.3000 | 0.0000 | 0.3000 |
| `b1[1]` | 0.1000 | -0.2940 | 0.2470 |
| `b1[2]` | -0.1000 | 0.1787 | -0.1893 |
| `w2[1]` | 0.7000 | -0.1094 | 0.7547 |
| `w2[2]` | -0.4000 | -0.0089 | -0.3955 |
| `b2` | 0.0500 | -0.4468 | 0.2734 |

The two derivatives for weights multiplying x2 are exactly zero because x2 = 0.
This does not mean their hidden neurons or biases have zero derivatives.

### Loss after one SGD step

Recompute the entire forward pass with all nine updated parameters:

```text
u_new = (0.4102, -0.0774)
h_new = (0.3887, -0.0772)
z_new = 0.5973
y_new = 0.6450
L_new = 0.4384 < 0.5921 = L_old
```

The loss decreases by 0.1537. Central finite differences
over all nine original parameters confirm the analytic gradient; the maximum
absolute error is 5.3993e-11.

## A2 - derivations

### 1. Softmax followed by cross-entropy

Let z have K components, let y be the correct class index, and let e_y be its
one-hot vector. In this subsection, y is a class index, rather than A1's scalar
prediction. Define S = Σ_k exp(z_k) and p_i = exp(z_i)/S. The quotient rule gives
the softmax Jacobian:

```text
∂p_i/∂z_j = p_i (I[i=j] - p_j)
```

Only p_y enters L = -log(p_y). Applying the chain rule component by component:

```text
∂L/∂z_j = -(1/p_y) ∂p_y/∂z_j
         = -(1/p_y) p_y (I[y=j] - p_j)
         = p_j - I[y=j]
Therefore, ∂L/∂z = p - e_y.
```

The same result follows from L = -z_y + log(Σ_k exp(z_k)). The derivative
of the first term is -e_y; the derivative of the second is p. For a mean loss
over N examples, divide the per-example gradients by N.

### 2. Fully connected layer on a batch

Let X have shape N × n, W have shape n × m, and b have shape 1 × m,
broadcast over the batch. Then Z = XW + b and the upstream gradient G = dL/dZ
has shape N × m. Use the Frobenius inner product for matrix differentials:

```text
dZ = dX W + X dW + 1_N db
dL = <G, dZ>
   = <G W^T, dX> + <X^T G, dW> + <1_N^T G, db>
```

Reading off the coefficient of each differential gives

| Gradient | Formula | Shape |
|---|---|---|
| dL/dW | X^T G | n × m |
| dL/db | 1_N^T G = sum of rows of G | 1 × m |
| dL/dX | G W^T | N × n |

For example, ∂L/∂W_ij = Σ_r G_rj X_ri, since W_ij contributes
X_ri W_ij to Z_rj for every row r. Bias gradients add over every broadcast
copy. Any averaging in the loss is already contained in G; do not divide by N again.

### 3. Batch normalisation in training mode

Derive one feature first, with N batch observations. The variance here is the
biased training variance (division by N), as in the question. Epsilon is a fixed
positive constant. Write

```text
μ = (1/N) Σ_i x_i
u_i = x_i - μ
v = (1/N) Σ_i u_i^2
r = (v + ε)^(-1/2)
x_hat_i = u_i r
y_i = γ x_hat_i + β
g_i = ∂L/∂y_i
```

The scale and shift derivatives follow directly from the last affine operation:

```text
∂L/∂γ = Σ_i g_i x_hat_i
∂L/∂β = Σ_i g_i
```

For the input derivative, set q_i = γ g_i. The gradient entering normalisation
is q. There are direct dependencies through u and indirect dependencies through
both batch statistics. The variance and mean derivatives are

```text
∂L/∂v = -(1/2) r^3 Σ_i q_i u_i
∂L/∂μ = -r Σ_i q_i + (∂L/∂v)(-2/N) Σ_i u_i
       = -r Σ_i q_i, because Σ_i u_i = 0.
```

Combining the direct, variance and mean paths to each x_i gives

```text
∂L/∂x_i = r q_i + (2/N) u_i (∂L/∂v) + (1/N)(∂L/∂μ)
         = γ r [g_i - mean(g) - x_hat_i mean(g x_hat)]
```

For X with shape N × D, let M(A) denote the mean along the batch axis, with
the result broadcast back to all rows. All products in the following single
vectorised input formula are elementwise:

```text
dX = (γ / sqrt(v + ε)) * [G - M(G) - X_hat * M(G * X_hat)]
dγ = sum_rows(G * X_hat)
dβ = sum_rows(G)
```

The scale, mean and variance vectors have one entry per feature. The formula
retains epsilon; it does not assume that mean(X_hat^2) is exactly one. Holding
μ and v constant in training would incorrectly discard two of the three input
gradient paths. Only evaluation with fixed running statistics has the simpler
input derivative γ r G.

## A3 - linear regions inside the unit square

### Switching lines and activation patterns

With a = 3 and b = 0, the three preactivations and the output are

```text
l1 = x1 - 0.3000; l2 = x2; l3 = x1 + x2 - 1.0000
h_i = max(l_i, 0)
f = h1 - 2 h2 + h3
```

The switching lines are x1 = 0.3000, x2 = 0.0000 and x1 + x2 = 1.0000.
The second line coincides with the lower edge of the square. Thus h2 is active
everywhere in the open square; its line creates no additional interior region.
The other two lines meet at (0.3000, 0.7000).

![A3 activation regions](results/part_a_regions.png)

Use activation bits (s1, s2, s3), where s_i = 1 exactly when l_i > 0. A region
means a full-dimensional open cell; its boundary values follow by continuity.
There are exactly four such cells:

| Pattern | Conditions in the open square | Affine function f |
|---|---|---|
| 010 | x1 < 0.3000; x1 + x2 < 1.0000 | -2 x2 |
| 011 | x1 < 0.3000; x1 + x2 > 1.0000 | x1 - x2 - 1.0000 |
| 110 | x1 > 0.3000; x1 + x2 < 1.0000 | x1 - 2 x2 - 0.3000 |
| 111 | x1 > 0.3000; x1 + x2 > 1.0000 | 2 x1 - x2 - 1.3000 |

Their closures have vertices, in order around each polygon:

- 010: (0.0000, 0.0000), (0.3000, 0.0000), (0.3000, 0.7000), (0.0000, 1.0000).
- 011: (0.0000, 1.0000), (0.3000, 0.7000), (0.3000, 1.0000).
- 110: (0.3000, 0.0000), (1.0000, 0.0000), (0.3000, 0.7000).
- 111: (0.3000, 0.7000), (1.0000, 0.0000), (1.0000, 1.0000), (0.3000, 1.0000).

Their areas are 0.2550, 0.0450, 0.2450 and 0.4550, which sum to 1.0000.
On x2 = 0, the strict-positive activation convention produces boundary-only
patterns 000 for x1 ≤ 0.3000 and 100 for x1 > 0.3000. They are not additional
two-dimensional regions. On either internal switching line, the corresponding
bit is zero; either adjacent affine formula still gives the same function value.

### Continuity across all boundaries

On the vertical boundary x1 = 0.3000:

- For x2 ≤ 0.7000, patterns 010 and 110 both give f = -2 x2.
- For x2 ≥ 0.7000, patterns 011 and 111 both give f = -x2 - 0.7000.

On the diagonal boundary, substitute x2 = 1.0000 - x1:

- For x1 ≤ 0.3000, patterns 010 and 011 both give f = 2 x1 - 2.0000.
- For x1 ≥ 0.3000, patterns 110 and 111 both give f = 3 x1 - 2.3000.

All four formulas give f = -1.4000 at (0.3000, 0.7000). On the lower edge,
f(x1, 0) = max(x1 - 0.3000, 0), agreeing with the interior limit. The remaining
outer edges are also continuous as restrictions of sums of continuous ReLU
functions. Hence there is no jump across any internal or external boundary.

### Maximum number of regions

Three lines in general position can create at most
**1 + 1 + 2 + 3 = 7 regions** in the entire plane. Adding the kth line creates at
most k new regions, since its at most k-1 distinct intersections divide it into
at most k segments. Equality requires no parallel pair and no common triple
intersection.

These particular three lines do attain seven regions in the full plane: their
pairwise intersections are (0.3000, 0.0000), (0.3000, 0.7000) and
(1.0000, 0.0000), all distinct. They do **not** attain seven inside the square.
The line x2 = 0 lies on its boundary, so the square only contains cells on one
side of that line. The vertical cut makes two cells and the diagonal, crossing
that cut in the interior, makes two more: **four interior regions**.

### Numerical verification

Central finite differences confirm all A1 and A2 derivatives with maximum absolute
error 3.7152e-10.
BatchNorm checks recompute both batch statistics for each perturbed input.
The four A3 formulas were checked at 10,000 interior points (maximum error
2.7756e-16); adjacent formulas were also checked on
their shared boundaries (maximum error 2.2204e-16).

Full-precision values and checks are in `results/part_a_checks.json`. Regenerate
this supplement with `python tools/build_part_a.py`. The measured experiments
and frozen test results from Parts B-C are unchanged.
