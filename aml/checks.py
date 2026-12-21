"""Finite differences and independent PyTorch comparisons (synthetic data only)."""
import json
import copy
from pathlib import Path
import numpy as np
from . import nn


def finite_difference(array, objective, step=1e-5):
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        try:
            array[index] = original + step
            plus = objective()
            array[index] = original - step
            minus = objective()
            result[index] = (plus - minus) / (2 * step)
        finally:
            array[index] = original
    return result


def error(actual, expected):
    scale = np.abs(actual) + np.abs(expected)
    significant = scale > 1e-7
    relative = float(np.max(np.abs(actual[significant] - expected[significant]) / scale[significant], initial=0))
    absolute = float(np.max(np.abs(actual - expected), initial=0))
    assert relative < 1e-5, (relative, absolute)
    assert np.max(np.abs(actual[~significant] - expected[~significant]), initial=0) < 1e-7
    return {'relative': relative, 'absolute': absolute}


def layer_check(name, layer, x, rng, records):
    y = layer.forward(x)
    upstream = rng.normal(size=y.shape)
    for p in layer.parameters():
        p.grad.fill(0)
    dx = layer.backward(upstream)
    objective = lambda: float(np.sum(layer.forward(x) * upstream))
    records[name + '.input'] = error(dx, finite_difference(x, objective))
    for i, p in enumerate(layer.parameters()):
        records[f'{name}.parameter{i}'] = error(p.grad.copy(), finite_difference(p.value, objective))


def torch_mlp_check(seed=17, hidden=5, inputs=4, classes=3, source_model=None, batch=None):
    import torch
    from torch import nn as tnn
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    model = (nn.mlp(hidden, seed, inputs=inputs, classes=classes, dtype=np.float64)
             if source_model is None else copy.deepcopy(source_model))
    for parameter in model.parameters():
        parameter.value = parameter.value.astype(np.float64)
        parameter.grad = np.zeros_like(parameter.value)
    for layer in model.layers:
        if isinstance(layer, nn.BatchNorm1d):
            layer.mean, layer.var = layer.mean.astype(np.float64), layer.var.astype(np.float64)
    reference = tnn.Sequential(tnn.Linear(inputs, hidden), tnn.BatchNorm1d(hidden), tnn.ReLU(), tnn.Identity(),
                               tnn.Linear(hidden, hidden), tnn.BatchNorm1d(hidden), tnn.ReLU(), tnn.Linear(hidden, classes)).double()
    x = rng.normal(size=(7, inputs)) if batch is None else np.asarray(batch, dtype=np.float64)
    p = model.layers[3].p
    mask = (rng.random((len(x), hidden)) >= p).astype(float) / (1 - p)
    model.layers[3].fixed_mask = mask

    class FixedDropout(tnn.Module):
        def forward(self, value):
            return value * torch.tensor(mask)

    reference[3] = FixedDropout()
    with torch.no_grad():
        for source, target in zip(model.layers, reference):
            if isinstance(source, nn.FullyConnected):
                target.weight.copy_(torch.tensor(source.W.value.T))
                target.bias.copy_(torch.tensor(source.b.value))
            elif isinstance(source, nn.BatchNorm1d):
                target.eps, target.momentum = source.eps, source.momentum
                target.weight.copy_(torch.tensor(source.gamma.value))
                target.bias.copy_(torch.tensor(source.beta.value))
                target.running_mean.copy_(torch.tensor(source.mean))
                target.running_var.copy_(torch.tensor(source.var))
    xt = torch.tensor(x, requires_grad=True)
    out = model.forward(x)
    expected = reference(xt)
    upstream = rng.normal(size=out.shape)
    dx = model.backward(upstream)
    expected.backward(torch.tensor(upstream))
    errors = {'outputs': float(np.max(np.abs(out - expected.detach().numpy()))),
              'inputs': float(np.max(np.abs(dx - xt.grad.numpy())))}
    for i, (source, target) in enumerate(zip(model.layers, reference)):
        if isinstance(source, nn.FullyConnected):
            errors[f'{i}.W'] = float(np.max(np.abs(source.W.grad.T - target.weight.grad.numpy())))
            errors[f'{i}.b'] = float(np.max(np.abs(source.b.grad - target.bias.grad.numpy())))
        elif isinstance(source, nn.BatchNorm1d):
            for key, a, b in [('gamma', source.gamma.grad, target.weight.grad.numpy()),
                              ('beta', source.beta.grad, target.bias.grad.numpy()),
                              ('running_mean', source.mean, target.running_mean.numpy()),
                              ('running_var', source.var, target.running_var.numpy())]:
                errors[f'{i}.{key}'] = float(np.max(np.abs(a - b)))
    # The biases before BN cancel under batch centring (up to floating-point error).
    errors['pre_bn_bias_max'] = float(max(np.abs(model.layers[i].b.grad).max() for i in (0, 4)))
    assert max(errors.values()) < 1e-6, errors
    return errors


def torch_conv_check(seed=19):
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(seed)
    records = {}
    for stride, padding in [(1, 0), (1, 1), (2, 1)]:
        layer = nn.Conv2d(2, 3, 3, rng, stride, padding, dtype=np.float64)
        x = rng.normal(size=(2, 2, 7, 6))
        xt = torch.tensor(x, requires_grad=True)
        wt = torch.tensor(layer.W.value, requires_grad=True)
        bt = torch.tensor(layer.b.value, requires_grad=True)
        actual = layer.forward(x)
        expected = F.conv2d(xt, wt, bt, stride=stride, padding=padding)
        g = rng.normal(size=actual.shape)
        dx = layer.backward(g)
        expected.backward(torch.tensor(g))
        errors = [np.max(np.abs(a - b)) for a, b in
                  [(actual, expected.detach().numpy()), (dx, xt.grad.numpy()),
                   (layer.W.grad, wt.grad.numpy()), (layer.b.grad, bt.grad.numpy())]]
        records[f'stride{stride}_padding{padding}'] = float(max(errors))
    assert max(records.values()) < 1e-6, records
    return records


def run_checks(output='results/checks.json'):
    rng = np.random.default_rng(41)  # Unit-test fixture, not a training seed.
    records = {}
    dense = nn.FullyConnected(4, 3, rng, dtype=np.float64)
    layer_check('FC', dense, rng.normal(size=(3, 4)), rng, records)
    layer_check('ReLU', nn.ReLU(), rng.normal(size=(4, 5)) + 0.13, rng, records)
    layer_check('Flatten', nn.Flatten(), rng.normal(size=(2, 2, 2, 3)), rng, records)
    dropout = nn.Dropout(0.3, rng)
    dropout.fixed_mask = (rng.random((4, 5)) >= 0.3) / 0.7
    layer_check('Dropout', dropout, rng.normal(size=(4, 5)), rng, records)
    layer_check('BN', nn.BatchNorm1d(4, dtype=np.float64), rng.normal(size=(5, 4)), rng, records)
    bn_rng = np.random.default_rng(41)
    layer_check('BN2d', nn.BatchNorm2d(2, dtype=np.float64), bn_rng.normal(size=(2, 2, 3, 3)), bn_rng, records)
    for stride, padding in [(1, 0), (2, 1)]:
        layer_check(f'Conv{stride}{padding}', nn.Conv2d(2, 2, 2, rng, stride, padding, np.float64),
                    rng.normal(size=(2, 2, 4, 5)), rng, records)
    for stride in (1, 2):
        layer_check(f'Pool{stride}', nn.MaxPool2d(2, stride), rng.normal(size=(2, 2, 4, 4)), rng, records)
    model = nn.mlp(4, 41, inputs=3, classes=3, dtype=np.float64)
    model.layers[3].fixed_mask = (rng.random((6, 4)) >= 0.2) / 0.8
    x = rng.normal(size=(6, 3))
    y = np.array([0, 1, 2, 2, 0, 1])

    def objective():
        loss, _ = nn.softmax_with_cross_entropy(model.forward(x), y)
        return loss + sum(0.5 * 0.03 * np.sum(p.value ** 2) for p in model.parameters() if p.value.ndim > 1)

    model.zero_grad()
    _, g = nn.softmax_with_cross_entropy(model.forward(x), y)
    dx = model.backward(g)
    nn.l2(model.parameters(), 0.03)
    records['model.input'] = error(dx, finite_difference(x, objective))
    for i, p in enumerate(model.parameters()):
        records[f'model.parameter{i}'] = error(p.grad.copy(), finite_difference(p.value, objective))
    logits = np.array([[1000., 1001., -1000.], [-1000., 1000., 999.]])
    targets = np.array([0, 2])
    loss, g = nn.softmax_with_cross_entropy(logits, targets)
    assert np.isfinite(loss) and np.isfinite(g).all()
    records['stable_loss'] = error(g, finite_difference(logits, lambda: nn.softmax_with_cross_entropy(logits, targets)[0]))
    # Evaluation dropout is the identity; BN evaluation uses running statistics.
    assert np.array_equal(dropout.forward(x, False), x)
    bn = nn.BatchNorm1d(3, dtype=np.float64)
    bn.forward(x)
    assert np.allclose(bn.forward(x, False), (x - bn.mean) / np.sqrt(bn.var + bn.eps))
    result = {'finite_differences': records, 'torch_conv': torch_conv_check(), 'torch_mlp': torch_mlp_check()}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    run_checks()
