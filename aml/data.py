"""Official torchvision data, track-safe splitting and NumPy augmentation."""
from pathlib import Path
import json
import numpy as np


def variant(value):
    value = str(value)
    if len(value) != 4 or not value.isascii() or not value.isdigit():
        raise ValueError('Set student_digits to exactly four digits; do not use an example variant.')
    a, b, c, d = map(int, value)
    return {'digits': value, 'a': a, 'b': b, 'c': c, 'd': d, 's': int(value), 'H': 100 + 10 * d}


def load_data(split='train', root='data'):
    from torchvision.datasets import GTSRB
    from PIL import Image
    cache = Path(root) / f'{split}_32.npz'
    if cache.exists():
        with np.load(cache) as arrays:
            return arrays['images'], arrays['labels'], arrays['tracks']
    ds = GTSRB(root=root, split=split, download=True)
    images, labels, tracks = [], [], []
    for path, label in ds._samples:
        with Image.open(path) as im:
            images.append(np.asarray(im.convert('RGB').resize((32, 32), Image.Resampling.BILINEAR)))
        labels.append(label)
        # Track numbers are only unique within a class, e.g. class/00012_00007.ppm.
        tracks.append(f'{label:02d}/{Path(path).stem.split("_")[0]}')
    images = np.stack(images).transpose(0, 3, 1, 2)
    labels, tracks = np.asarray(labels), np.asarray(tracks)
    np.savez_compressed(cache, images=images, labels=labels, tracks=tracks)
    return images, labels, tracks


def split_data(labels, tracks, seed, track_safe=True, fraction=0.2):
    rng = np.random.default_rng(seed)
    train, valid = [], []
    if not track_safe:
        # Match the class sizes of the track split, isolating leakage from data size.
        _, reference_valid, _ = split_data(labels, tracks, seed, True, fraction)
        validation_counts = {label: int(np.sum(labels[reference_valid] == label)) for label in np.unique(labels)}
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if track_safe:
            units = np.unique(tracks[indices])
            shuffled = rng.permutation(units)
            count = min(len(units) - 1, max(1, round(fraction * len(units))))
            is_valid = np.isin(tracks[indices], shuffled[:count])
        else:
            is_valid = np.zeros(len(indices), dtype=bool)
            is_valid[rng.permutation(len(indices))[:validation_counts[label]]] = True
        train.extend(indices[~is_valid])
        valid.extend(indices[is_valid])
    train, valid = np.asarray(train), np.asarray(valid)
    overlap = len(set(tracks[train]) & set(tracks[valid]))
    if track_safe:
        assert overlap == 0, 'A physical sign leaked across the split.'
    return train, valid, {'training_images': len(train), 'validation_images': len(valid),
                          'shared_tracks': overlap, 'total_tracks': len(np.unique(tracks))}


def normalise(images):
    return images.astype(np.float32) / 127.5 - 1


def affine_bilinear(x, rng):
    """Vectorised inverse mapping and bilinear sampling, using only NumPy."""
    n, _, h, w = x.shape
    angle = rng.uniform(-15, 15, n).astype(x.dtype) * np.pi / 180
    scale = rng.uniform(0.9, 1.1, n).astype(x.dtype)
    c, s = (np.cos(angle) / scale)[:, None, None], (np.sin(angle) / scale)[:, None, None]
    yy, xx = np.meshgrid(np.arange(h, dtype=x.dtype) - (h - 1) / 2,
                         np.arange(w, dtype=x.dtype) - (w - 1) / 2, indexing='ij')
    shift = rng.uniform(-2, 2, (n, 2)).astype(x.dtype)
    sx = np.clip(c * xx + s * yy + (w - 1) / 2 + shift[:, 0, None, None], 0, w - 1)
    sy = np.clip(-s * xx + c * yy + (h - 1) / 2 + shift[:, 1, None, None], 0, h - 1)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (sx - x0).astype(x.dtype), (sy - y0).astype(x.dtype)

    def sample(rows, cols):
        return x[np.arange(n)[:, None, None], :, rows, cols].transpose(0, 3, 1, 2)

    wx, wy = wx[:, None], wy[:, None]
    return ((1 - wx) * (1 - wy) * sample(y0, x0) + wx * (1 - wy) * sample(y0, x1)
            + (1 - wx) * wy * sample(y1, x0) + wx * wy * sample(y1, x1))


def augment(x, rng, affine=False):
    """Small geometric/exposure changes; never flip a directional sign."""
    n, _, h, w = x.shape
    if affine:
        out = affine_bilinear(x, rng)
    else:
        shifts = rng.integers(-2, 3, size=(n, 2))
        rows = np.clip(np.arange(h)[None, :] + shifts[:, :1], 0, h - 1)
        cols = np.clip(np.arange(w)[None, :] + shifts[:, 1:], 0, w - 1)
        out = x[np.arange(n)[:, None, None], :, rows[:, :, None], cols[:, None, :]].transpose(0, 3, 1, 2)
    gain = rng.uniform(0.8, 1.2, size=(n, 1, 1, 1)).astype(x.dtype)
    offset = rng.uniform(-0.1, 0.1, size=(n, 1, 1, 1)).astype(x.dtype)
    return np.clip(out * gain + offset, -1, 1)


if __name__ == '__main__':
    images, labels, tracks = load_data('train')
    print(json.dumps({'images': list(images.shape), 'labels': len(np.unique(labels)),
                      'tracks': len(np.unique(tracks))}, indent=2))
