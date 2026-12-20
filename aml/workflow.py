"""The same workflow is callable from a notebook or the command line."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from . import nn
from .checks import run_checks, torch_mlp_check
from .data import variant, load_data, split_data, normalise
from .train import fit_numpy, load_numpy_state, fit_torch, torch_model, torch_predict, numpy_predict, final_test
from .geometry import run_geometry
from .report import imbalance_summary


def training_protocol(config):
    settings = {key: value for key, value in config.items() if key != 'run_final_test'}
    return {'variant': variant(config['student_digits']), 'config': settings, 'version': 1}


def cached_numpy(model, name, *args, **kwargs):
    if Path(f'results/{name}.npz').exists():
        return load_numpy_state(model, name), json.loads(Path(f'results/{name}_history.json').read_text())
    return fit_numpy(model, *args, name=name, **kwargs)


def cached_torch(name, *args, **kwargs):
    if Path(f'results/{name}.pt').exists():
        import torch
        model = torch_model()
        model.load_state_dict(torch.load(f'results/{name}.pt', map_location='cpu', weights_only=True))
        return model, json.loads(Path(f'results/{name}_history.json').read_text())
    return fit_torch(*args, name=name, **kwargs)


def execute(config):
    v = variant(config['student_digits'])
    threadpool_limits(2)
    Path('results').mkdir(exist_ok=True)
    protocol = training_protocol(config)
    lock = Path('results/protocol.json')
    if lock.exists() and json.loads(lock.read_text()) != protocol:
        raise ValueError('Existing experiments use different settings. Archive results before changing the protocol.')
    lock.write_text(json.dumps(protocol, indent=2))
    run_checks()
    crosscheck = torch_mlp_check(v['s'], hidden=v['H'], inputs=3072, classes=43)
    Path('results/full_width_crosscheck.json').write_text(json.dumps(crosscheck, indent=2))
    images, labels, tracks = load_data('train')
    assert len(images) == 26640 and len(np.unique(tracks)) == 888
    train, valid, info = split_data(labels, tracks, v['s'])
    random_train, random_valid, random_info = split_data(labels, tracks, v['s'], track_safe=False)
    split_report = {'track': info, 'random': random_info}
    Path('results/splits.json').write_text(json.dumps(split_report, indent=2))
    x = normalise(images)
    flat = x.reshape(len(x), -1)
    seed = v['s']
    common = dict(seed=seed, batch_size=128)
    # One fixed 32-image diagnostic, drawn only from the training portion.
    subset = np.random.default_rng(seed).choice(train, size=32, replace=False)
    overfit_model = nn.mlp(v['H'], seed, dropout=0)
    for layer in overfit_model.layers:
        if isinstance(layer, nn.BatchNorm1d):
            layer.momentum = 1.0  # A single tiny batch must not retain initial running statistics.
    model, history = cached_numpy(overfit_model, 'overfit32_calibrated',
                                   flat[subset], labels[subset], flat[subset], labels[subset],
                                   seed=seed, epochs=20, batch_size=32, lr=0.03, weight_decay=0)
    overfit_accuracy = float(np.mean(numpy_predict(model, flat[subset]).argmax(1) == labels[subset]))
    Path('results/overfit32.json').write_text(json.dumps({'accuracy': overfit_accuracy,
            'epochs': len(history), 'passed': overfit_accuracy == 1.0 and len(history) <= 20}, indent=2))
    mlp, track_history = cached_numpy(nn.mlp(v['H'], seed), 'mlp_track', flat[train], labels[train],
                                      flat[valid], labels[valid], epochs=config['mlp_epochs'], **common)
    random_model, random_history = cached_numpy(nn.mlp(v['H'], seed), 'mlp_random', flat[random_train],
                              labels[random_train], flat[random_valid], labels[random_valid],
                              epochs=config['mlp_epochs'], **common)
    gap = {'track_validation_accuracy': max(r['val_accuracy'] for r in track_history),
           'random_validation_accuracy': max(r['val_accuracy'] for r in random_history)}
    gap['random_minus_track'] = gap['random_validation_accuracy'] - gap['track_validation_accuracy']
    Path('results/split_gap.json').write_text(json.dumps(gap, indent=2))
    cnn, cnn_history = cached_numpy(nn.cnn(seed), 'numpy_cnn', x[train], labels[train], x[valid], labels[valid],
                    epochs=config['cnn_epochs'], augmentation=True, **common)
    timing = {'cpu_epoch_seconds': [r['seconds'] for r in cnn_history],
              'maximum_seconds': max(r['seconds'] for r in cnn_history),
              'under_180_seconds': max(r['seconds'] for r in cnn_history) < 180,
              'measurement': 'Training epoch plus validation, on this host; not a laptop certification.'}
    Path('results/cnn_timing.json').write_text(json.dumps(timing, indent=2))
    baseline, _ = cached_torch('torch_unweighted', x[train], labels[train], x[valid], labels[valid],
                               seed=seed, epochs=config['torch_epochs'])
    weighted, _ = cached_torch('torch_weighted', x[train], labels[train], x[valid], labels[valid],
                               seed=seed, epochs=config['torch_epochs'], weighted=True)
    base_pred = torch_predict(baseline, x[valid]).argmax(1)
    weight_pred = torch_predict(weighted, x[valid]).argmax(1)
    imbalance_summary(labels[train], labels[valid], base_pred, weight_pred)
    selected_name = 'torch_weighted' if np.mean(weight_pred == labels[valid]) > np.mean(base_pred == labels[valid]) else 'torch_unweighted'
    Path('results/selection.json').write_text(json.dumps({'model': selected_name, 'criterion': 'track-validation accuracy'}, indent=2))
    if not Path('results/geometry.json').exists():
        run_geometry(seed, config['geometry_epochs'])
    if config['run_final_test']:
        # No test image is loaded until all architecture and checkpoint choices are frozen.
        test_images, test_labels, _ = load_data('test')
        selected = weighted if selected_name == 'torch_weighted' else baseline
        final_test({'mlp': mlp, 'numpy_cnn': cnn, 'torch_best': selected}, test_images, test_labels, protocol)
    return {'status': 'completed', 'variant': v, 'selected_torch_model': selected_name}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--digits', required=True, help='Last four student-ID digits, including leading zeros')
    parser.add_argument('--final-test', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path('config.json').read_text())
    config['student_digits'] = args.digits
    config['run_final_test'] = args.final_test
    print(execute(config))
