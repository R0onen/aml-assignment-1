"""Activation-pattern regions and their exact local affine maps."""
import json
from pathlib import Path
import time
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from . import nn
from .train import log_run


def pattern_and_output(model, x):
    patterns = []
    for layer in model.layers:
        if isinstance(layer, nn.ReLU):
            patterns.append(x > 0)
        x = layer.forward(x, False)
    return np.concatenate(patterns, axis=1), x


def regions(model, grid):
    pattern, _ = pattern_and_output(model, grid)
    packed = np.packbits(pattern, axis=1)
    unique, inverse = np.unique(packed, axis=0, return_inverse=True)
    return len(unique), inverse


def affine_map(model, point):
    matrix = np.eye(2)
    offset = np.zeros(2)
    value = point[None, :]
    for layer in model.layers:
        if isinstance(layer, nn.FullyConnected):
            matrix = matrix @ layer.W.value
            offset = offset @ layer.W.value + layer.b.value
            value = layer.forward(value, False)
        else:
            mask = (value[0] > 0).astype(float)
            matrix *= mask
            offset *= mask
            value = np.maximum(value, 0)
    return matrix, offset


def moons_model(widths, rng):
    layers, inputs = [], 2
    for width in widths:
        layers.extend([nn.FullyConnected(inputs, width, rng, np.float64), nn.ReLU()])
        inputs = width
    layers.append(nn.FullyConnected(inputs, 2, rng, np.float64))
    return nn.Sequential(*layers)


def run_geometry(seed, epochs=150, run_suffix=''):
    x, y = make_moons(n_samples=1000, noise=0.2, random_state=seed)
    xt, xv, yt, yv = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
    axis_x = np.linspace(x[:, 0].min() - 0.4, x[:, 0].max() + 0.4, 400)
    axis_y = np.linspace(x[:, 1].min() - 0.4, x[:, 1].max() + 0.4, 400)
    gx, gy = np.meshgrid(axis_x, axis_y)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    snapshots = {0, 1, 5, 20, epochs}
    results = {}
    for widths in [(8,), (32,), (128,), (16, 16)]:
        rng = np.random.default_rng(seed)
        model = moons_model(widths, rng)
        optimiser = nn.Adam(model.parameters(), lr=0.01)
        history, counts = [], []
        start = time.perf_counter()
        for epoch in range(epochs + 1):
            if epoch in snapshots:
                count, inverse = regions(model, grid)
                counts.append({'epoch': epoch, 'regions': count})
            if epoch == epochs:
                break
            for ids in np.array_split(rng.permutation(len(xt)), 8):
                model.zero_grad()
                loss, g = nn.softmax_with_cross_entropy(model.forward(xt[ids]), yt[ids])
                model.backward(g)
                optimiser.step()
            prediction = model.forward(xv, False).argmax(1)
            history.append(float(np.mean(prediction == yv)))
        # Choose the most populated sampled region, rather than a boundary point.
        region = int(np.bincount(inverse).argmax())
        points = grid[inverse == region]
        matrix, offset = affine_map(model, points[0])
        residual = float(np.max(np.abs(points @ matrix + offset - model.forward(points, False))))
        assert residual < 1e-10
        name = 'moons_' + '_'.join(map(str, widths))
        settings = {'widths': widths, 'epochs': epochs, 'lr': 0.01, 'grid': [400, 400],
                    'affine_points': len(points), 'affine_max_error': residual}
        log_run(name + run_suffix, seed, settings, history[-1], time.perf_counter() - start)
        results[name] = {'counts': counts, 'validation_accuracy': history[-1],
                         'affine_matrix': matrix.tolist(), 'affine_offset': offset.tolist(),
                         'affine_points': len(points), 'affine_max_error': residual,
                         'affine_region_id': region, 'affine_reference_point': points[0].tolist(),
                         'affine_pattern': pattern_and_output(model, points[:1])[0][0].astype(int).tolist()}
        np.savez_compressed(f'results/{name}_weights.npz',
                            **{f'p{i}': p.value for i, p in enumerate(model.parameters())})
        np.savez_compressed(f'results/{name}_regions.npz', regions=inverse.reshape(400, 400),
                            axis_x=axis_x, axis_y=axis_y, x=x, y=y)
        print(name, results[name], flush=True)
    Path('results/geometry.json').write_text(json.dumps(results, indent=2))
    return results
