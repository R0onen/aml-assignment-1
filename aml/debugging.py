"""Controlled reproduction of a real split bug found during development."""
import json
from pathlib import Path
import numpy as np
from . import nn
from .data import split_data
from .train import fit_numpy


def reproduce_split_bug(x, labels, tracks, seed, hidden, corrected_history):
    """Reproduce the old algorithm transparently; do not invent an earlier run date."""
    rng = np.random.default_rng(seed)
    old_train, old_valid = [], []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        selected = np.zeros(len(indices), dtype=bool)
        selected[rng.permutation(len(indices))[:round(0.2 * len(indices))]] = True
        old_train.extend(indices[~selected])
        old_valid.extend(indices[selected])
    old_train, old_valid = np.asarray(old_train), np.asarray(old_valid)
    new_train, new_valid, _ = split_data(labels, tracks, seed, track_safe=False)
    name = 'bug_reproduction_random_split'
    if not Path(f'results/{name}_history.json').exists():
        _, history = fit_numpy(nn.mlp(hidden, seed), x[old_train], labels[old_train],
                               x[old_valid], labels[old_valid], seed, name, epochs=50)
    else:
        history = json.loads(Path(f'results/{name}_history.json').read_text())
    result = {'description': 'Later controlled reproduction of the original, previously discovered split-size bug.',
              'seed': seed, 'epochs_each': 50,
              'before_fix_algorithm': {'training_images': len(old_train), 'validation_images': len(old_valid),
                  'validation_accuracy': max(row['val_accuracy'] for row in history)},
              'after_fix_algorithm': {'training_images': len(new_train), 'validation_images': len(new_valid),
                  'validation_accuracy': max(row['val_accuracy'] for row in corrected_history)},
              'conclusion': 'The old random split used different per-class training sizes from the track split. '
                            'The corrected comparison isolates leakage from sample count. These two scores '
                            'use different validation samples and cannot estimate a causal accuracy benefit.'}
    Path('results/split_bug_training.json').write_text(json.dumps(result, indent=2))
    return result
