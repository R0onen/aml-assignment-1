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
from .train import (fit_numpy, load_numpy_state, fit_torch, torch_model, torch_predict,
                    numpy_predict, final_test, TorchPredictor, log_run, recalibrate_batchnorm)
from .geometry import run_geometry
from .report import imbalance_summary
from .debugging import reproduce_split_bug


def training_protocol(config):
    settings = {key: value for key, value in config.items() if key != 'run_final_test'}
    return {'variant': variant(config['student_digits']), 'config': settings, 'version': 2,
            'selection_policy': 'Track validation: four NumPy CNN candidates; PyTorch single models or probability mean, with optional clean-training BN calibration and five fixed translations.'}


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
    assert len(images) == 26640 and len(np.unique(tracks)) == 888 and len(np.unique(labels)) == 43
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
            'epochs': len(history), 'first_perfect_eval_epoch': next((r['epoch'] for r in history if r['val_accuracy'] == 1.0), None),
            'bn_momentum': 1.0, 'passed': overfit_accuracy == 1.0 and len(history) <= 20}, indent=2))
    mlp, track_history = cached_numpy(nn.mlp(v['H'], seed), 'mlp_track', flat[train], labels[train],
                                      flat[valid], labels[valid], epochs=config['mlp_epochs'], **common)
    trained_check = torch_mlp_check(seed, hidden=v['H'], inputs=3072, classes=43,
                                    source_model=mlp, batch=flat[train[:7]])
    Path('results/trained_mlp_crosscheck.json').write_text(json.dumps(trained_check, indent=2))
    random_model, random_history = cached_numpy(nn.mlp(v['H'], seed), 'mlp_random', flat[random_train],
                              labels[random_train], flat[random_valid], labels[random_valid],
                              epochs=config['mlp_epochs'], **common)
    reproduce_split_bug(flat, labels, tracks, seed, v['H'], random_history)
    gap = {'track_validation_accuracy': max(r['val_accuracy'] for r in track_history),
           'random_validation_accuracy': max(r['val_accuracy'] for r in random_history)}
    gap['random_minus_track'] = gap['random_validation_accuracy'] - gap['track_validation_accuracy']
    Path('results/split_gap.json').write_text(json.dumps(gap, indent=2))
    cnn, cnn_history = cached_numpy(nn.cnn(seed), 'numpy_cnn', x[train], labels[train], x[valid], labels[valid],
                    epochs=config['cnn_epochs'], augmentation=True, **common)
    # Same small architecture; improve invariance using NumPy-only affine sampling.
    refined, refined_history = cached_numpy(load_numpy_state(nn.cnn(seed), 'numpy_cnn'), 'numpy_cnn_affine',
                    x[train], labels[train], x[valid], labels[valid], epochs=config['cnn_refine_epochs'], lr=0.0002,
                    augmentation='affine', **common)
    base_score = max(r['val_accuracy'] for r in cnn_history)
    refined_score = max(r['val_accuracy'] for r in refined_history)
    cnn_selection = 'numpy_cnn_affine' if refined_score > base_score else 'numpy_cnn'
    if refined_score > base_score:
        cnn = refined
    balanced, balanced_history = cached_numpy(load_numpy_state(nn.cnn(seed), cnn_selection), 'numpy_cnn_balanced',
                    x[train], labels[train], x[valid], labels[valid], epochs=config['cnn_balance_epochs'],
                    lr=0.0002, augmentation='affine', balanced_sampling=True, **common)
    balanced_score = max(r['val_accuracy'] for r in balanced_history)
    if balanced_score > max(base_score, refined_score):
        cnn, cnn_selection = balanced, 'numpy_cnn_balanced'
    with threadpool_limits(1):
        compact, compact_history = cached_numpy(nn.cnn_compact(seed), 'numpy_cnn_compact',
                        x[train], labels[train], x[valid], labels[valid], epochs=config['cnn_compact_epochs'],
                        lr=0.001, augmentation='affine', **common)
    compact_score = max(r['val_accuracy'] for r in compact_history)
    if compact_score > max(base_score, refined_score, balanced_score):
        cnn, cnn_selection = compact, 'numpy_cnn_compact'
    Path('results/numpy_selection.json').write_text(json.dumps({'model': cnn_selection,
             'validation_scores': {'numpy_cnn': base_score, 'numpy_cnn_affine': refined_score,
                                   'numpy_cnn_balanced': balanced_score, 'numpy_cnn_compact': compact_score}}, indent=2))
    all_cnn_epochs = cnn_history + refined_history + balanced_history + compact_history
    timing = {'cpu_epoch_seconds': [r['seconds'] for r in all_cnn_epochs],
              'maximum_seconds': max(r['seconds'] for r in all_cnn_epochs),
              'under_180_seconds': max(r['seconds'] for r in all_cnn_epochs) < 180,
              'measurement': 'Training epoch plus validation, on this host; not a laptop certification.'}
    Path('results/cnn_timing.json').write_text(json.dumps(timing, indent=2))
    baseline, _ = cached_torch('torch_unweighted', x[train], labels[train], x[valid], labels[valid],
                               seed=seed, epochs=config['torch_epochs'])
    weighted, _ = cached_torch('torch_weighted', x[train], labels[train], x[valid], labels[valid],
                               seed=seed, epochs=config['torch_epochs'], weighted=True)
    base_pred = torch_predict(baseline, x[valid]).argmax(1)
    weight_pred = torch_predict(weighted, x[valid]).argmax(1)
    _, imbalance_figure = imbalance_summary(labels[train], labels[valid], base_pred, weight_pred)
    import matplotlib.pyplot as plt
    plt.close(imbalance_figure)
    candidates = {'unweighted': TorchPredictor([baseline]), 'weighted': TorchPredictor([weighted]),
                  'mean': TorchPredictor([baseline, weighted]),
                  'unweighted_tta5': TorchPredictor([baseline], True),
                  'weighted_tta5': TorchPredictor([weighted], True),
                  'mean_tta5': TorchPredictor([baseline, weighted], True)}
    calibrated_models = {}
    for name, model in [('unweighted', baseline), ('weighted', weighted)]:
        start = time.perf_counter()
        calibrated_models[name] = recalibrate_batchnorm(model, x[train], seed)
        score = float(np.mean(torch_predict(calibrated_models[name], x[valid]).argmax(1) == labels[valid]))
        log_run('calibration_' + name, seed, {'stage': 'BN statistics only; no gradient updates',
                'clean_training_images': len(train)}, score, time.perf_counter() - start)
    calibrated_base, calibrated_weighted = calibrated_models['unweighted'], calibrated_models['weighted']
    candidates.update({'clean_bn_unweighted': TorchPredictor([calibrated_base]),
                       'clean_bn_weighted': TorchPredictor([calibrated_weighted]),
                       'clean_bn_mean': TorchPredictor([calibrated_base, calibrated_weighted]),
                       'clean_bn_unweighted_tta5': TorchPredictor([calibrated_base], True),
                       'clean_bn_weighted_tta5': TorchPredictor([calibrated_weighted], True),
                       'clean_bn_mean_tta5': TorchPredictor([calibrated_base, calibrated_weighted], True)})
    scores = {}
    for name, predictor in candidates.items():
        start = time.perf_counter()
        scores[name] = float(np.mean(predictor.predict(x[valid]).argmax(1) == labels[valid]))
        log_run('inference_' + name, seed, {'stage': 'validation-only inference selection',
                'models': len(predictor.models), 'tta5': predictor.tta,
                'clean_bn': name.startswith('clean_bn')}, scores[name], time.perf_counter() - start)
    # Insertion order breaks ties in favour of the simpler strategy.
    selected_name = max(scores, key=scores.get)
    Path('results/selection.json').write_text(json.dumps({'model': selected_name,
            'criterion': 'track-validation accuracy; simpler strategy wins ties', 'scores': scores}, indent=2))
    if not Path('results/geometry.json').exists():
        with threadpool_limits(1):
            run_geometry(seed, config['geometry_epochs'])
    if config['run_final_test']:
        # No test image is loaded until all architecture and checkpoint choices are frozen.
        test_images, test_labels, _ = load_data('test')
        assert len(test_images) == 12630 and len(np.unique(test_labels)) == 43
        selected = candidates[selected_name]
        final_test({'mlp': mlp, 'numpy_cnn': cnn, 'torch_best': selected,
                    'torch_unweighted': baseline, 'torch_weighted': weighted}, test_images, test_labels, protocol)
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
