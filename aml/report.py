"""Figures and numerical summaries generated directly from experiment outputs."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix, recall_score, balanced_accuracy_score

CLASS_NAMES = [
    'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60', 'Speed limit 70',
    'Speed limit 80', 'End speed limit 80', 'Speed limit 100', 'Speed limit 120', 'No passing',
    'No passing for heavy vehicles', 'Right of way at intersection', 'Priority road', 'Yield',
    'Stop', 'No vehicles', 'Heavy vehicles prohibited', 'No entry', 'General caution',
    'Dangerous curve left', 'Dangerous curve right', 'Double curve', 'Bumpy road',
    'Slippery road', 'Road narrows right', 'Road work', 'Traffic signals', 'Pedestrians',
    'Children crossing', 'Bicycles crossing', 'Ice or snow', 'Wild animals crossing',
    'End restrictions', 'Turn right ahead', 'Turn left ahead', 'Ahead only', 'Straight or right',
    'Straight or left', 'Keep right', 'Keep left', 'Roundabout', 'End no passing',
    'End no passing for heavy vehicles']


def style():
    plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 160, 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': 0.15})


def imbalance_markdown(result):
    baseline, weighted = result['models']
    lines = [f"**Evaluation: {result['evaluation_split']}.**", '',
             '| Model | Accuracy | Balanced accuracy |', '|---|---:|---:|']
    for row in result['models']:
        lines.append(f"| {row['model']} | {row['accuracy']:.2%} | {row['balanced_accuracy']:.2%} |")
    for title, classes_key, recall_key in [('Five rarest classes', 'rare_classes', 'rare_class_recall'),
                                           ('Five weakest baseline classes', 'weakest_classes', 'weakest_class_recall')]:
        lines.extend(['', f'**{title}**', '', '| Class | Training images | Unweighted recall | Weighted recall |', '|---|---:|---:|---:|'])
        for cls, before, after in zip(baseline[classes_key], baseline[recall_key], weighted[recall_key]):
            count = result.get('training_class_counts', [None] * 43)[cls]
            lines.append(f'| {cls}: {CLASS_NAMES[cls]} | {count if count is not None else "N/A"} | {before:.2%} | {after:.2%} |')
    lines.extend(['', f"Rare/weak class overlap: {result['rare_weak_overlap']}."])
    return '\n'.join(lines)


def experiment_markdown(rows):
    changes = {
        'overfit32': '32 images; dropout off; BN momentum 0.1',
        'overfit32_calibrated': 'Same 32 images; BN momentum 1.0',
        'mlp_track': 'Required MLP; track split', 'mlp_random': 'Same MLP; matched random split',
        'numpy_cnn': 'Two-convolution baseline; translation and exposure',
        'numpy_cnn_affine': 'Continue baseline with NumPy rotations and scaling',
        'numpy_cnn_balanced': 'Add inverse-frequency sampling to affine refinement',
        'numpy_cnn_compact': 'Smaller CNN: Conv-BN blocks 16/32/64 and a 128-unit head',
        'torch_unweighted': 'Six-convolution CNN; ordinary cross-entropy',
        'torch_weighted': 'Same CNN; inverse-frequency-weighted cross-entropy',
        'calibration_unweighted': 'Fit BN statistics to clean training images; weights fixed',
        'calibration_weighted': 'Same BN calibration for the weighted CNN; weights fixed',
        'bug_reproduction_random_split': 'Controlled reproduction of the earlier unequal split sizes'}
    lines = ['| Run | Change | Validation accuracy | Seconds |', '|---|---|---:|---:|']
    for row in rows:
        name, settings = row['run'], json.loads(row['hyperparameters'])
        fallback = (f"Moons MLP: hidden widths {settings['widths']}" if 'widths' in settings
                    else settings.get('stage', name))
        change = changes.get(name, fallback)
        if name.startswith('inference_'):
            change = f"{settings['models']} trained model(s); {5 if settings['tta5'] else 1} fixed view(s)"
            if settings.get('clean_bn'):
                change += "; BN statistics fitted to clean training images"
        elif 'epochs' in settings:
            change += f"; {settings['epochs']} epochs"
        if name.endswith('_affine_evidence'):
            change += '; repeat to save activation masks and weights'
        score = float(row['validation_accuracy']) if row['validation_accuracy'] else -1
        value = f'{score:.2%}' if score >= 0 else 'N/A'
        if row['status'] != 'completed':
            change += '; ' + row['status']
        lines.append(f"| {name} | {change} | {value} | {float(row['seconds']):.1f} |")
    return '\n'.join(lines)


def plot_history(name):
    history = json.loads(Path(f'results/{name}_history.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout='constrained')
    epochs = [r['epoch'] for r in history]
    for ax, metric, label in zip(axes, ['loss', 'accuracy'], ['Cross-entropy + training regularisation', 'Accuracy']):
        ax.plot(epochs, [r[metric] for r in history], label='Training')
        ax.plot(epochs, [r['val_' + metric] for r in history], label='Validation')
        ax.set(xlabel='Epoch', ylabel=label, title=f'{name}: {metric}')
        ax.legend()
    fig.savefig(f'results/{name}_curves.png')
    return fig


def imbalance_summary(train_labels, validation_labels, baseline_prediction, weighted_prediction,
                      split='track validation', suffix=''):
    classes = np.arange(43)
    counts = np.bincount(train_labels, minlength=43)
    rare = np.argsort(counts, kind='stable')[:5]
    base_recall = recall_score(validation_labels, baseline_prediction, labels=classes, average=None, zero_division=0)
    weakest = np.argsort(base_recall, kind='stable')[:5]
    rows = []
    for name, prediction in [('unweighted', baseline_prediction), ('weighted', weighted_prediction)]:
        recall = recall_score(validation_labels, prediction, labels=classes, average=None, zero_division=0)
        rows.append({'model': name, 'accuracy': float(np.mean(validation_labels == prediction)),
                     'balanced_accuracy': float(balanced_accuracy_score(validation_labels, prediction)),
                     'rare_classes': rare.tolist(), 'rare_class_recall': recall[rare].tolist(),
                     'weakest_classes': weakest.tolist(), 'weakest_class_recall': recall[weakest].tolist()})
    result = {'evaluation_split': split, 'models': rows, 'training_class_counts': counts.tolist(),
              'rare_weak_overlap': sorted(set(rare.tolist()) & set(weakest.tolist())),
              'conclusion': 'Rarity measures frequency; low recall also depends on visual similarity, blur, '
                            'lighting and viewpoint. The weakest set is fixed from the unweighted model '
                            'so that the comparison does not change its target after reweighting.'}
    Path(f'results/imbalance{suffix}.json').write_text(json.dumps(result, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for ax, ids, key, title in [(axes[0], rare, 'rare_class_recall', 'Five rarest classes'),
                                (axes[1], weakest, 'weakest_class_recall', 'Five weakest baseline classes')]:
        positions = np.arange(5)
        for j, row in enumerate(rows):
            ax.bar(positions + (j - 0.5) * 0.36, row[key], width=0.36, label=row['model'])
        ax.set(xticks=positions, xticklabels=ids, ylim=(0, 1.05), xlabel='Class ID', ylabel='Recall', title=title)
        ax.legend()
    fig.savefig(f'results/imbalance{suffix}.png')
    return result, fig


def confusion_figures(images, targets, prediction):
    cm = confusion_matrix(targets, prediction, labels=np.arange(43))
    fig, ax = plt.subplots(figsize=(9, 8), layout='constrained')
    im = ax.imshow(cm, cmap='Blues')
    ax.grid(False)
    ax.set(title='Final test confusion matrix', xlabel='Predicted class', ylabel='True class',
           xticks=np.arange(0, 43, 2), yticks=np.arange(0, 43, 2))
    fig.colorbar(im, ax=ax, label='Images')
    fig.savefig('results/confusion_matrix.png')
    figures, pairs = [fig], []
    offdiag = cm.copy()
    np.fill_diagonal(offdiag, 0)
    for flat in np.argsort(offdiag.ravel())[::-1][:2]:
        true, guessed = np.unravel_index(flat, offdiag.shape)
        ids = np.flatnonzero((targets == true) & (prediction == guessed))
        if not len(ids):
            continue
        fig, axes = plt.subplots(2, 5, figsize=(10, 4.7), layout='constrained')
        fig.suptitle(f'{true}: {CLASS_NAMES[true]} → {guessed}: {CLASS_NAMES[guessed]}\n{len(ids)} errors')
        for i, ax in enumerate(axes.ravel()):
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if i < min(10, len(ids)):
                ax.imshow(images[ids[i]].transpose(1, 2, 0))
                ax.set_title(f'Test index {ids[i]}')
            else:
                ax.text(0.5, 0.5, 'No additional error', ha='center', va='center', fontsize=8)
        fig.savefig(f'results/confusion_{true}_{guessed}.png')
        figures.append(fig)
        pairs.append({'true': int(true), 'predicted': int(guessed), 'true_name': CLASS_NAMES[true],
                      'predicted_name': CLASS_NAMES[guessed], 'count': len(ids),
                      'shown': min(10, len(ids)), 'indices': ids[:10].tolist(),
                      'mean_pixel_brightness': float(images[ids].mean()),
                      'interpretation_status': 'Inspect these actual errors; describe the shared visual features '
                                               'and visible acquisition problems before submission.'})
    Path('results/confusions.json').write_text(json.dumps(pairs, indent=2))
    return figures, pairs


def plot_geometry(seed=3084):
    report = json.loads(Path('results/geometry.json').read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout='constrained')
    for ax, (name, data) in zip(axes.ravel(), report.items()):
        with np.load(f'results/{name}_regions.npz') as arrays:
            count = int(arrays['regions'].max()) + 1
            palette = 0.55 + 0.4 * np.random.default_rng(seed).random((count, 3))
            ax.imshow(arrays['regions'], origin='lower', interpolation='nearest', cmap=ListedColormap(palette),
                      extent=[arrays['axis_x'][0], arrays['axis_x'][-1], arrays['axis_y'][0], arrays['axis_y'][-1]],
                      aspect='auto')
            for label, colour in [(0, '#173C79'), (1, '#A72A35')]:
                points = arrays['x'][arrays['y'] == label]
                ax.scatter(points[:, 0], points[:, 1], c=colour, s=5, alpha=0.45, label=f'Class {label}')
        ax.set(title=f'{name}: {data["counts"][-1]["regions"]} sampled regions', xlabel='x1', ylabel='x2')
        ax.grid(False)
        ax.legend(loc='upper right', fontsize=7)
    fig.savefig('results/regions.png')
    trace, ax = plt.subplots(figsize=(8, 3.7), layout='constrained')
    for name, data in report.items():
        ax.plot([r['epoch'] for r in data['counts']], [r['regions'] for r in data['counts']], 'o-', label=name)
    ax.set(title='Activation-pattern regions during training', xlabel='Epoch', ylabel='Distinct sampled patterns')
    ax.legend()
    trace.savefig('results/region_counts.png')
    return fig, trace
