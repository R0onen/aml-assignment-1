"""Shared experiment logging, NumPy training and a small PyTorch CNN."""
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from . import nn
from .data import augment, normalise


def log_run(name, seed, hyperparameters, validation_accuracy, seconds, status='completed'):
    path = Path('results/experiments.csv')
    path.parent.mkdir(exist_ok=True)
    row = {'date_utc': datetime.now(timezone.utc).isoformat(), 'run': name, 'seed': seed,
           'hyperparameters': json.dumps(hyperparameters, sort_keys=True),
           'validation_accuracy': validation_accuracy, 'seconds': seconds, 'status': status}
    fresh = not path.exists()
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def numpy_predict(model, x, batch_size=256):
    return np.concatenate([model.forward(x[i:i + batch_size], False)
                           for i in range(0, len(x), batch_size)])


def fit_numpy(model, x, y, xv, yv, seed, name, epochs=30, batch_size=128,
              lr=0.001, weight_decay=1e-4, augmentation=False, optimiser='adam', balanced_sampling=False):
    rng = np.random.default_rng(seed)
    opt = (nn.Adam if optimiser == 'adam' else nn.SGD)(model.parameters(), lr=lr)
    history, best, best_state = [], -1, None
    start = time.perf_counter()
    settings = dict(epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                    augmentation=augmentation, optimiser=optimiser, balanced_sampling=balanced_sampling,
                    parameters=sum(p.value.size for p in model.parameters()))
    try:
        if balanced_sampling:
            sample_weights = 1 / np.bincount(y)[y].astype(float)
            sample_weights /= sample_weights.sum()
        for epoch in range(epochs):
            before = time.perf_counter()
            opt.lr = nn.cosine_lr(lr, epoch, epochs)
            total_loss, correct = 0., 0
            order = (rng.choice(len(x), size=len(x), replace=True, p=sample_weights)
                     if balanced_sampling else rng.permutation(len(x)))
            for indices in np.array_split(order, max(1, (len(x) + batch_size - 1) // batch_size)):
                batch = augment(x[indices], rng, affine=augmentation == 'affine') if augmentation else x[indices]
                model.zero_grad()
                logits = model.forward(batch)
                loss, g = nn.softmax_with_cross_entropy(logits, y[indices])
                model.backward(g)
                loss += nn.l2(model.parameters(), weight_decay)
                opt.step()
                total_loss += loss * len(indices)
                correct += np.sum(logits.argmax(axis=1) == y[indices])
            valid_logits = numpy_predict(model, xv)
            val_loss, _ = nn.softmax_with_cross_entropy(valid_logits, yv)
            val_acc = float(np.mean(valid_logits.argmax(axis=1) == yv))
            row = dict(epoch=epoch + 1, loss=total_loss / len(x), accuracy=float(correct / len(x)),
                       val_loss=val_loss, val_accuracy=val_acc, seconds=time.perf_counter() - before)
            history.append(row)
            print(name, row, flush=True)
            if val_acc > best:
                best, best_state = val_acc, copy.deepcopy(model)
    except BaseException:
        log_run(name, seed, settings, best, time.perf_counter() - start, 'failed_or_interrupted')
        raise
    elapsed = time.perf_counter() - start
    log_run(name, seed, settings, best, elapsed)
    Path(f'results/{name}_history.json').write_text(json.dumps(history, indent=2))
    state = {f'p{i}': p.value for i, p in enumerate(best_state.parameters())}
    for i, layer in enumerate(best_state.layers):
        if isinstance(layer, nn.BatchNorm1d):
            state[f'mean{i}'], state[f'var{i}'] = layer.mean, layer.var
    np.savez_compressed(f'results/{name}.npz', **state)
    return best_state, history


def load_numpy_state(model, name):
    with np.load(f'results/{name}.npz') as state:
        for i, p in enumerate(model.parameters()):
            p.value[:] = state[f'p{i}']
        for i, layer in enumerate(model.layers):
            if isinstance(layer, nn.BatchNorm1d):
                layer.mean[:], layer.var[:] = state[f'mean{i}'], state[f'var{i}']
    return model


def torch_model():
    import torch.nn as tnn
    layers = []
    channels = 3
    for width in [16, 32, 64]:
        layers.extend([tnn.Conv2d(channels, width, 3, padding=1, bias=False),
                       tnn.BatchNorm2d(width), tnn.ReLU(),
                       tnn.Conv2d(width, width, 3, padding=1, bias=False),
                       tnn.BatchNorm2d(width), tnn.ReLU(), tnn.MaxPool2d(2)])
        channels = width
    layers.extend([tnn.Flatten(), tnn.Linear(64 * 4 * 4, 128), tnn.ReLU(),
                   tnn.Dropout(0.2), tnn.Linear(128, 43)])
    return tnn.Sequential(*layers)


def torch_predict(model, x, batch_size=256):
    import torch
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i + batch_size]).to(device)).cpu().numpy()
                               for i in range(0, len(x), batch_size)])


class TorchPredictor:
    """Average class probabilities; optionally use five fixed one-pixel translations."""
    def __init__(self, models, tta=False):
        self.models, self.tta = models, tta

    def predict(self, x):
        shifts = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] if self.tta else [(0, 0)]
        total = np.zeros((len(x), 43), dtype=np.float64)
        for dy, dx in shifts:
            # Edge padding, rather than wrapping pixels from the other image edge.
            padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='edge')
            view = padded[:, :, 1 + dy:33 + dy, 1 + dx:33 + dx].copy()
            for model in self.models:
                logits = torch_predict(model, view)
                exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                total += exp / exp.sum(axis=1, keepdims=True)
        return np.log(np.maximum(total / (len(self.models) * len(shifts)), 1e-30))


def recalibrate_batchnorm(model, x, seed, batch_size=256):
    """Fit only BN running statistics to clean training images; weights stay fixed."""
    import torch
    from torch.optim.swa_utils import update_bn
    calibrated = copy.deepcopy(model)
    for parameter in calibrated.parameters():
        parameter.grad = None
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(x))
    batches = (torch.from_numpy(x[order[i:i + batch_size]]) for i in range(0, len(x), batch_size))
    update_bn(batches, calibrated, device=next(calibrated.parameters()).device)
    return calibrated.eval()


def fit_torch(x, y, xv, yv, seed, name, epochs=60, weighted=False, lr=0.001, batch_size=128):
    import torch
    import torch.nn.functional as F
    from torchvision.transforms import RandomAffine, InterpolationMode
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = torch_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    counts = np.bincount(y, minlength=43)
    weights = 1 / np.maximum(counts, 1).astype(np.float32)
    weights /= weights.mean()
    criterion_weights = torch.tensor(weights, device=device) if weighted else None
    transform = RandomAffine(15, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=8,
                             interpolation=InterpolationMode.BILINEAR)
    history, best, best_state = [], -1, None
    start = time.perf_counter()
    settings = dict(epochs=epochs, batch_size=batch_size, lr=lr, weighted=weighted,
                    parameters=sum(p.numel() for p in model.parameters()),
                    architecture='conv(16,16)-pool-conv(32,32)-pool-conv(64,64)-pool-fc128-fc43',
                    augmentation='affine and NumPy exposure/translation', device=str(device))
    try:
        for epoch in range(epochs):
            before = time.perf_counter()
            for group in opt.param_groups:
                group['lr'] = nn.cosine_lr(lr, epoch, epochs)
            model.train()
            loss_sum, correct = 0., 0
            for ids in np.array_split(rng.permutation(len(x)), max(1, (len(x) + batch_size - 1) // batch_size)):
                batch = torch.from_numpy(augment(x[ids], rng)).to(device)
                batch = transform(batch)
                targets = torch.tensor(y[ids], dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                logits = model(batch)
                loss = F.cross_entropy(logits, targets, weight=criterion_weights)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(ids)
                correct += int((logits.argmax(1) == targets).sum())
            valid_logits = torch_predict(model, xv)
            val_loss, _ = nn.softmax_with_cross_entropy(valid_logits, yv)
            val_acc = float(np.mean(valid_logits.argmax(1) == yv))
            row = dict(epoch=epoch + 1, loss=loss_sum / len(x), accuracy=correct / len(x),
                       val_loss=val_loss, val_accuracy=val_acc, seconds=time.perf_counter() - before)
            history.append(row)
            print(name, row, flush=True)
            if val_acc > best:
                best, best_state = val_acc, copy.deepcopy(model.state_dict())
    except BaseException:
        log_run(name, seed, settings, best, time.perf_counter() - start, 'failed_or_interrupted')
        raise
    log_run(name, seed, settings, best, time.perf_counter() - start)
    model.load_state_dict(best_state)
    torch.save(best_state, f'results/{name}.pt')
    Path(f'results/{name}_history.json').write_text(json.dumps(history, indent=2))
    return model, history


def final_test(models, test_images, targets, protocol):
    """One frozen evaluation; refuse to silently replace an existing test result."""
    path = Path('results/final_test.json')
    if path.exists():
        stored = json.loads(path.read_text())
        if stored['protocol'] != protocol:
            raise RuntimeError('Test was already used for another frozen protocol. Do not tune on it.')
        return stored
    result = {'protocol': protocol, 'date_utc': datetime.now(timezone.utc).isoformat(), 'models': {}}
    x = normalise(test_images)
    for name, model in models.items():
        if isinstance(model, nn.Sequential):
            logits = numpy_predict(model, x.reshape(len(x), -1) if name == 'mlp' else x)
        elif isinstance(model, TorchPredictor):
            logits = model.predict(x)
        else:
            logits = torch_predict(model, x)
        prediction = logits.argmax(axis=1)
        np.savez_compressed(f'results/{name}_test_predictions.npz', predictions=prediction, targets=targets)
        result['models'][name] = {'accuracy': float(np.mean(prediction == targets)),
                                 'test_images': len(targets)}
    path.write_text(json.dumps(result, indent=2))
    return result
