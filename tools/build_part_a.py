"""Generate and independently check the typed theory supplement for variant 3084."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def numerical_gradient(function, values, step=1e-6):
    values = values.copy()
    gradient = np.empty_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + step
        plus = function(values)
        values[index] = original - step
        minus = function(values)
        values[index] = original
        gradient[index] = (plus - minus) / (2 * step)
    return gradient


def a1_forward(parameters):
    W = parameters[:4].reshape(2, 2)
    b = parameters[4:6]
    w = parameters[6:8]
    bias = parameters[8]
    x = np.array([0.3, 0.0])
    u = W @ x + b
    h = np.tanh(u)
    z = w @ h + bias
    y = 1 / (1 + np.exp(-z))
    loss = np.logaddexp(0, -z)  # Binary cross-entropy, target = 1.
    return u, h, z, y, loss


def verify():
    parameters = np.array([0.5, -0.8, 0.4, 0.3, 0.1, -0.1, 0.7, -0.4, 0.05])
    u, h, z, y, loss = a1_forward(parameters)
    delta_z = y - 1
    delta_u = delta_z * parameters[6:8] * (1 - h ** 2)
    gradient = np.r_[np.outer(delta_u, [0.3, 0.0]).ravel(), delta_u, delta_z * h, delta_z]
    numeric = numerical_gradient(lambda p: a1_forward(p)[-1], parameters)
    error_a1 = float(np.max(np.abs(gradient - numeric)))
    updated = parameters - 0.5 * gradient
    new_u, new_h, new_z, new_y, new_loss = a1_forward(updated)
    assert new_loss < loss

    rng = np.random.default_rng(3084)
    # Check A2 identities against central finite differences of scalar objectives.
    logits = rng.normal(size=5)
    target = 2
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    expected = probabilities.copy()
    expected[target] -= 1
    softmax_error = float(np.max(np.abs(expected - numerical_gradient(
        lambda q: np.logaddexp.reduce(q) - q[target], logits))))

    X, W, b, G = rng.normal(size=(4, 3)), rng.normal(size=(3, 2)), rng.normal(size=2), rng.normal(size=(4, 2))
    fc_errors = {
        'X': float(np.max(np.abs(G @ W.T - numerical_gradient(lambda q: np.sum((q @ W + b) * G), X)))),
        'W': float(np.max(np.abs(X.T @ G - numerical_gradient(lambda q: np.sum((X @ q + b) * G), W)))),
        'b': float(np.max(np.abs(G.sum(axis=0) - numerical_gradient(lambda q: np.sum((X @ W + q) * G), b)))),
    }

    X, gamma, beta, G = rng.normal(size=(5, 3)), rng.normal(size=3), rng.normal(size=3), rng.normal(size=(5, 3))
    epsilon = 1e-5

    def batchnorm(q, scale, shift):
        centred = q - q.mean(axis=0)
        inverse_std = 1 / np.sqrt(np.mean(centred ** 2, axis=0) + epsilon)
        return scale * centred * inverse_std + shift

    centred = X - X.mean(axis=0)
    inverse_std = 1 / np.sqrt(np.mean(centred ** 2, axis=0) + epsilon)
    normalised = centred * inverse_std
    dX = gamma * inverse_std * (G - G.mean(axis=0) - normalised * np.mean(G * normalised, axis=0))
    bn_errors = {
        'X': float(np.max(np.abs(dX - numerical_gradient(lambda q: np.sum(batchnorm(q, gamma, beta) * G), X)))),
        'gamma': float(np.max(np.abs(np.sum(G * normalised, axis=0) - numerical_gradient(lambda q: np.sum(batchnorm(X, q, beta) * G), gamma)))),
        'beta': float(np.max(np.abs(G.sum(axis=0) - numerical_gradient(lambda q: np.sum(batchnorm(X, gamma, q) * G), beta)))),
    }

    # Check all four affine formulas at actual interior points.
    points = rng.uniform(1e-4, 1 - 1e-4, size=(10000, 2))
    first, second = points.T
    patterns = (first > 0.3).astype(int) * 4 + 2 + (first + second > 1).astype(int)
    expected_values = np.maximum(first - 0.3, 0) - 2 * second + np.maximum(first + second - 1, 0)
    affine_values = np.select([patterns == 2, patterns == 3, patterns == 6, patterns == 7],
                             [-2 * second, first - second - 1,
                              first - 2 * second - 0.3, 2 * first - second - 1.3])
    region_error = float(np.max(np.abs(expected_values - affine_values)))
    assert set(patterns) == {2, 3, 6, 7}
    boundaries = np.linspace(0, 1, 1001)
    # Adjacent formulas agree along each shared edge, including their intersection.
    lower = boundaries[boundaries <= 0.7]
    upper = boundaries[boundaries >= 0.7]
    boundary_errors = [np.max(np.abs(-2 * lower - (0.3 - 2 * lower - 0.3))),
                       np.max(np.abs((0.3 - upper - 1) - (0.6 - upper - 1.3)))]
    left = boundaries[boundaries <= 0.3]
    right = boundaries[boundaries >= 0.3]
    boundary_errors += [np.max(np.abs(-2 * (1 - left) - (left - (1 - left) - 1))),
                        np.max(np.abs((right - 2 * (1 - right) - 0.3) - (2 * right - (1 - right) - 1.3)))]
    boundary_error = float(max(boundary_errors))
    areas = [0.255, 0.045, 0.245, 0.455]
    assert np.isclose(sum(areas), 1)
    assert max(error_a1, softmax_error, *fc_errors.values(), *bn_errors.values()) < 1e-6
    assert max(region_error, boundary_error) < 1e-12
    return {
        'variant': '3084', 'target': 1, 'input': [0.3, 0.0],
        'parameter_order': ['W1[1,1]', 'W1[1,2]', 'W1[2,1]', 'W1[2,2]', 'b1[1]', 'b1[2]', 'w2[1]', 'w2[2]', 'b2'],
        'parameters': parameters.tolist(), 'u': u.tolist(), 'h': h.tolist(),
        'z': float(z), 'y': float(y), 'loss': float(loss),
        'delta_z': float(delta_z), 'delta_u': delta_u.tolist(),
        'gradient': gradient.tolist(), 'updated_parameters': updated.tolist(),
        'updated_u': new_u.tolist(), 'updated_h': new_h.tolist(),
        'updated_z': float(new_z), 'updated_y': float(new_y), 'updated_loss': float(new_loss),
        'verification': {'a1_gradient_max_absolute_error': error_a1,
                         'softmax_gradient_max_absolute_error': softmax_error,
                         'fully_connected_max_absolute_errors': fc_errors,
                         'batchnorm_max_absolute_errors': bn_errors,
                         'region_points_checked': len(points),
                         'region_max_absolute_error': region_error,
                         'boundary_max_absolute_error': boundary_error},
        'region_patterns': ['010', '011', '110', '111'], 'region_areas': areas,
    }


def draw_graph(result):
    fig, ax = plt.subplots(figsize=(9.5, 3.8), layout='constrained')
    ax.set_xlim(0, 1.22)
    ax.set_ylim(0, 1)
    ax.axis('off')
    nodes = {
        'x1': (0.06, 0.72, 'x1 = 0.3000'), 'x2': (0.06, 0.25, 'x2 = 0.0000'),
        'u1': (0.31, 0.72, 'u1 = 0.2500\n(+ b1[1] = 0.1000)'),
        'u2': (0.31, 0.25, 'u2 = 0.0200\n(+ b1[2] = -0.1000)'),
        'h1': (0.52, 0.72, 'h1 = tanh(u1)\n0.2449'),
        'h2': (0.52, 0.25, 'h2 = tanh(u2)\n0.0200'),
        'z': (0.78, 0.49, 'z = 0.2134\n(+ b2 = 0.0500)'),
        'y': (0.97, 0.49, 'y = sigmoid(z)\n0.5532'),
        'L': (1.15, 0.49, 'L = BCE(y, t)\n0.5921'),
    }
    for name, (x, y, label) in nodes.items():
        ax.text(x, y, label, ha='center', va='center', fontsize=9.5,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#edf4f6', edgecolor='#286c82'), zorder=3)

    def arrow(start, end):
        x1, y1, _ = nodes[start]
        x2, y2, _ = nodes[end]
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#647b87', shrinkA=39, shrinkB=46), zorder=1)

    for start, end in [('x1', 'u1'), ('x2', 'u1'), ('x1', 'u2'), ('x2', 'u2'),
                       ('u1', 'h1'), ('u2', 'h2'), ('h1', 'z'), ('h2', 'z'), ('z', 'y'), ('y', 'L')]:
        arrow(start, end)
    for x, y, text in [(0.18, 0.81, '0.5000'), (0.25, 0.60, '-0.8000'),
                        (0.22, 0.39, '0.4000'), (0.18, 0.16, '0.3000'),
                        (0.64, 0.69, '0.7000'), (0.64, 0.29, '-0.4000')]:
        ax.text(x, y, text, fontsize=9, ha='center', color='#195b72',
                bbox=dict(facecolor='white', edgecolor='none', pad=1))
    ax.annotate('target t = 1', xy=(1.15, 0.58), xytext=(1.15, 0.88), ha='center', fontsize=9,
                arrowprops=dict(arrowstyle='->', color='#647b87'))
    ax.set_title('A1: computational graph for variant 3084', fontsize=14, loc='left', pad=8)
    ax.text(0.61, 0.025, 'Edges into u1 and u2 carry W1; edges into z carry w2. Biases are shown in the sum nodes.',
            ha='center', fontsize=9, color='#647b87')
    fig.savefig(OUT / 'part_a_graph.png', dpi=180)
    plt.close(fig)


def draw_regions():
    fig, ax = plt.subplots(figsize=(7.5, 6.3), layout='constrained')
    polygons = [([(0, 0), (.3, 0), (.3, .7), (0, 1)], '#dcecf3'),
                ([(0, 1), (.3, .7), (.3, 1)], '#f2d8dc'),
                ([(.3, 0), (1, 0), (.3, .7)], '#f5e9c9'),
                ([(.3, .7), (1, 0), (1, 1), (.3, 1)], '#dcebd9')]
    for vertices, colour in polygons:
        ax.add_patch(Polygon(vertices, closed=True, facecolor=colour, edgecolor='none'))
    ax.axvline(.3, color='#286c82', lw=2, label='h1 switch: x1 = 0.3')
    ax.plot([0, 1], [1, 0], color='#9c4d5d', lw=2, ls='--', label='h3 switch: x1 + x2 = 1')
    ax.axhline(0, color='#b47828', lw=4, label='h2 switch: x2 = 0 (boundary)', zorder=5)
    for x, y, pattern in [(.14, .35, '010'), (.22, .93, '011'), (.53, .18, '110'), (.70, .65, '111')]:
        ax.text(x, y, pattern, ha='center', va='center', fontsize=14, weight='bold', color='#193441')
    ax.scatter([.3], [.7], s=38, color='#193441', zorder=6)
    ax.annotate('(0.3, 0.7)', (.3, .7), xytext=(.38, .80), fontsize=10,
                arrowprops=dict(arrowstyle='->', color='#647b87'))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='x1', ylabel='x2', aspect='equal',
           title='A3: four full-dimensional activation regions')
    ax.set_xticks([0, .3, .7, 1])
    ax.set_yticks([0, .3, .7, 1])
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), fontsize=9, frameon=False)
    fig.savefig(OUT / 'part_a_regions.png', dpi=180)
    plt.close(fig)


def fmt(value):
    return f'{0.0 if abs(value) < 0.00005 else value:.4f}'


def write_markdown(r):
    rows = '\n'.join(f'| `{name}` | {fmt(value)} | {fmt(grad)} | {fmt(update)} |'
                     for name, value, grad, update in zip(r['parameter_order'], r['parameters'], r['gradient'], r['updated_parameters']))
    check = r['verification']
    text = f'''# Part A - typed theory supplement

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
h1 = tanh(u1) = {fmt(r['h'][0])}
h2 = tanh(u2) = {fmt(r['h'][1])}
z  = 0.7000 h1 - 0.4000 h2 + 0.0500 = {fmt(r['z'])}
y  = 1 / (1 + exp(-z)) = {fmt(r['y'])}
L  = -log(y) = {fmt(r['loss'])}
```

Calculations use full precision internally; displayed numerical answers are
rounded to four decimal places. In particular, rounded h or y is not substituted
back into later calculations.

### Backward pass and all nine parameter gradients

For binary cross-entropy, dL/dy = (y-t)/(y(1-y)), while dy/dz = y(1-y).
The product gives the output preactivation derivative, δ = dL/dz = y-t.
Use tanh'(u) = 1 - tanh(u)^2 at the hidden layer.

```text
δ = y - t = {fmt(r['delta_z'])}
q1 = dL/du1 = δ w2[1] (1 - h1^2) = {fmt(r['delta_u'][0])}
q2 = dL/du2 = δ w2[2] (1 - h2^2) = {fmt(r['delta_u'][1])}
dL/dW1 = q x^T; dL/db1 = q
dL/dw2 = δ h;   dL/db2 = δ
```

The final column also shows the simultaneous SGD update with α = 0.5000:
each updated parameter is its original value minus α times its original gradient.

| Parameter | Original value | Loss gradient | After SGD |
|---|---|---|---|
{rows}

The two derivatives for weights multiplying x2 are exactly zero because x2 = 0.
This does not mean their hidden neurons or biases have zero derivatives.

### Loss after one SGD step

Recompute the entire forward pass with all nine updated parameters:

```text
u_new = ({fmt(r['updated_u'][0])}, {fmt(r['updated_u'][1])})
h_new = ({fmt(r['updated_h'][0])}, {fmt(r['updated_h'][1])})
z_new = {fmt(r['updated_z'])}
y_new = {fmt(r['updated_y'])}
L_new = {fmt(r['updated_loss'])} < {fmt(r['loss'])} = L_old
```

The loss decreases by {fmt(r['loss'] - r['updated_loss'])}. Central finite differences
over all nine original parameters confirm the analytic gradient; the maximum
absolute error is {check['a1_gradient_max_absolute_error']:.4e}.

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
error {max(check['a1_gradient_max_absolute_error'], check['softmax_gradient_max_absolute_error'], *check['fully_connected_max_absolute_errors'].values(), *check['batchnorm_max_absolute_errors'].values()):.4e}.
BatchNorm checks recompute both batch statistics for each perturbed input.
The four A3 formulas were checked at 10,000 interior points (maximum error
{check['region_max_absolute_error']:.4e}); adjacent formulas were also checked on
their shared boundaries (maximum error {check['boundary_max_absolute_error']:.4e}).

Full-precision values and checks are in `results/part_a_checks.json`. Regenerate
this supplement with `python tools/build_part_a.py`. The measured experiments
and frozen test results from Parts B-C are unchanged.
'''
    (ROOT / 'PART_A.md').write_text(text)


def main():
    OUT.mkdir(exist_ok=True)
    result = verify()
    (OUT / 'part_a_checks.json').write_text(json.dumps(result, indent=2) + '\n')
    draw_graph(result)
    draw_regions()
    write_markdown(result)
    print(json.dumps(result['verification'], indent=2))


if __name__ == '__main__':
    main()
