"""Build the deliverable notebook from readable, version-controlled sources."""
from pathlib import Path
import base64
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md('''
# Advanced Machine Learning
## Take-home assignment 1

**Yernur Kazhyakpar · AML52-EN · English implementation and experiment report**

**Variant 3084: a=3, b=0, c=8, d=4; seed=3084; H=140.** This notebook includes
an original AI-assisted implementation and measured experiments. No accuracy
threshold is claimed without a recorded final test result. A typed Part A supplement
is appended; the assignment still requires the student's personal handwritten scan.
Part D is an individual oral defense.

**Assistance and collaboration.** OpenAI Codex drafted the implementation, checks,
workflow and text. Human discussions: none, as confirmed by the student. Substantial AI drafting goes beyond the document's
stated concept-lookup/debugging allowance. Review what may be retained with the
instructor and personally adapt the work as required. The oral defense must be
performed independently.

This file includes all implementation modules. Run it in a writable directory with
the dependencies in `requirements.txt` installed. The first cells write the modules;
later cells run diagnostics and, once configured, the experiments.
''')

if (ROOT / 'results/summary.md').exists():
    md((ROOT / 'results/summary.md').read_text())

code('''
from pathlib import Path
import os, sys, json, csv, io, contextlib, platform
for directory in ['aml', 'results', 'tmp/matplotlib', 'tmp/cache']:
    Path(directory).mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(Path('tmp/matplotlib').resolve())
os.environ['XDG_CACHE_HOME'] = str(Path('tmp/cache').resolve())
''')

md('''
## Implementation

The library has one `Param` type and explicit forward/backward methods. Images use
NCHW layout. Fully connected layers use batch-first matrices. The NumPy modules
do not use autograd. PyTorch is imported only for independent comparisons and B3.

Convolution uses `im2col` and matrix multiplication. The inverse operation loops
only over kernel offsets, accumulating all images and positions in one array
operation per offset. There are no Python loops over pixels. Max pooling routes
the upstream gradient to the selected maximum and sums overlapping contributions.
''')

for filename in ['aml/__init__.py', 'aml/nn.py', 'aml/data.py', 'aml/checks.py',
                 'aml/train.py', 'aml/debugging.py', 'aml/geometry.py', 'aml/report.py', 'aml/workflow.py']:
    source = (ROOT / filename).read_text()
    code(f'%%writefile {filename}\n{source}')

md('''
## Configuration and reproducibility

Enter **your own** last four student-ID digits as a four-character string. Leading
zeros matter. The seed is the integer represented by those digits, and the required
hidden width is `H = 100 + 10*d`. An example variant is deliberately not substituted.

`RUN_TRAINING` runs or resumes the fixed training recipe. `RUN_FINAL_TEST` remains
false until validation-based selection is complete; then it authorises the one
frozen evaluation. Changing this switch does not change the training protocol.
All actual training runs write date, seed, hyperparameters, validation accuracy
and elapsed time to CSV. Cached checkpoints avoid repeating completed runs.
''')

code('''
STUDENT_DIGITS = '3084'  # Last four student-ID digits supplied by the student.
RUN_TRAINING = True
RUN_FINAL_TEST = True

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from threadpoolctl import threadpool_limits
from aml import nn
from aml.data import variant, load_data, split_data, normalise
from aml.checks import run_checks, torch_mlp_check
from aml.report import style, plot_history, plot_geometry, imbalance_summary, imbalance_markdown, experiment_markdown, confusion_figures
from aml.workflow import execute
threadpool_limits(2)
style()
%matplotlib inline

V = variant(STUDENT_DIGITS) if STUDENT_DIGITS is not None else None
config = dict(student_digits=STUDENT_DIGITS, mlp_epochs=50, cnn_epochs=40,
              torch_epochs=80, geometry_epochs=150, cnn_refine_epochs=20, cnn_balance_epochs=20, cnn_compact_epochs=40, run_final_test=RUN_FINAL_TEST)
print('Variant:', V if V else 'BLOCKED - last four student-ID digits required')
print('Python:', platform.python_version(), '| NumPy:', np.__version__)
if Path('results/environment.json').exists():
    print('Recorded execution environment:', json.loads(Path('results/environment.json').read_text()))
''')

md('''
## Part A - personal handwritten work

The assignment explicitly rejects typed or AI-generated answers to Part A.
A completed typed study supplement for variant 3084 is appended at the end of
this notebook at the student's request. For the assessment, personally solve
A1-A3 on paper, round to four decimal places, scan the pages and append them
to the exported PDF.

Before submission, check that your pages include the computational graph,
the full forward pass, all nine parameter gradients, the SGD update and loss check;
the three requested derivations; and the activation-region drawing, affine maps
and continuity checks for your own variant. A3 needs special care when a line lies
on a boundary or passes through another intersection.
''')

md('''
## B1 - numerical correctness before training

Finite differences use float64 and centred perturbations. Each small test covers
every input and parameter entry; the full-model check uses a reduced width with
the required sequence of layers, stable cross-entropy and L2 regularisation.
The dropout mask stays fixed. Training-mode BatchNorm uses the biased batch
variance, while its running variance uses the unbiased estimate for compatibility
with PyTorch. Evaluation uses only running statistics.

The reported relative error is `abs(analytic-numeric)/(abs(analytic)+abs(numeric))`.
When that denominator is at most `1e-7`, only absolute error is meaningful. All
significant-gradient relative errors must stay below `1e-5`.
''')

code('''
with contextlib.redirect_stdout(io.StringIO()) as captured:
    checks = run_checks()
Path('results/checks-console.txt').write_text(captured.getvalue())
finite = checks['finite_differences']
print('Checked derivative groups:', len(finite))
print('Largest significant relative error:', max(r['relative'] for r in finite.values()))
print('Largest convolution/PyTorch absolute error:', max(checks['torch_conv'].values()))
print('Largest MLP/PyTorch absolute error:', max(checks['torch_mlp'].values()))
fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
names = list(finite)
ax.bar(range(len(names)), [max(finite[n]['relative'], 1e-16) for n in names], color='#286C82', label='Maximum relative error')
ax.axhline(1e-5, color='#BB493D', linestyle='--', label='Required tolerance')
ax.set(yscale='log', title='Finite-difference gradient checks', ylabel='Maximum relative error',
       xlabel='Derivative group', xticks=range(len(names)), xticklabels=names)
plt.setp(ax.get_xticklabels(), rotation=75, ha='right', fontsize=7)
ax.legend()
fig.savefig('results/gradient_checks.png')
plt.show()
''')

md('''
**Why some gradients vanish.** The bias of either FC layer immediately preceding
training-mode BatchNorm disappears when its batch mean is subtracted. Changing
this shared bias cannot change the normalised activations, so its data-loss
gradient is zero analytically. Floating-point evaluation can leave residuals
around machine precision. Biases are excluded from L2, so this implementation
does not add a regularisation gradient to them. In evaluation mode, fixed running
statistics change this argument. ReLU can additionally block inactive paths.

**Optimisation.** SGD stores momentum; Adam stores both moments and applies bias
correction at every step. Training uses a cosine learning-rate schedule with a
small positive floor. Gradients accumulate until `zero_grad()` is called.

**The 32-image test.** The workflow disables dropout, raises the learning rate,
uses BatchNorm momentum 1.0 to avoid retaining initial statistics for a single
batch, and trains only 32 training images for at most 20 epochs. Reaching 100% checks
the combined data/loss/backpropagation/update path. It says nothing about
generalisation. Its actual pass/fail result is printed after training.
''')

md('''
## GTSRB - the validation unit is a physical sign

Images are loaded with torchvision's official GTSRB train split and resized to
32 x 32 RGB. A track key combines the class directory with the filename prefix;
track numbers alone repeat between classes. Track splitting uses
`numpy.random.default_rng(s)` separately within each class. There is no shared
track between training and validation.

For a fair leakage comparison, the random split has the same per-class image
counts as the track split. Both MLP runs use identical initialisation and training
hyperparameters. Their measured validation difference is reported after training;
an optimistic random-split score is a hypothesis, not a fabricated measurement.
The test split is not loaded in these cells.
''')

code('''
images, labels, tracks = load_data('train')
print('Training image shape:', images.shape)
print('Classes:', len(np.unique(labels)), '| Physical-sign tracks:', len(np.unique(tracks)))
counts = np.bincount(labels, minlength=43)
print('Training class-count range:', int(counts.min()), 'to', int(counts.max()))
fig, ax = plt.subplots(figsize=(10, 3.4), layout='constrained')
ax.bar(np.arange(43), counts, color='#286C82', label='Training images')
ax.legend()
ax.set(title='GTSRB training class frequencies', xlabel='Class ID', ylabel='Images')
fig.savefig('results/class_frequencies.png')
plt.show()
if V:
    ti, vi, split_info = split_data(labels, tracks, V['s'])
    rt, rv, random_info = split_data(labels, tracks, V['s'], track_safe=False)
    print('Track split:', split_info)
    print('Matched random split:', random_info)
else:
    print('Personal split and leakage experiment: BLOCKED - student-ID digits required.')
''')

md('''
## B2 and B3 - small models and independent cross-checks

**NumPy CNN:** 12 filters of size 5, pooling, 24 filters of size 3, pooling,
then a 128-unit dense layer and 43 logits. Augmentation uses small translations
and exposure changes in NumPy; a subsequent 20-epoch low-rate refinement adds
NumPy-only bilinear rotations and scaling. Validation chooses between the two
checkpoints. A further 20-epoch candidate uses inverse-frequency sampling to
address the weak rare classes observed on track validation. Only validation
selects the final checkpoint. A smaller alternative uses three Conv-BN-ReLU-Pool
blocks of widths 16, 32 and 64, then a 128-unit head. It has 160,811 parameters,
fewer than the two-convolution baseline, and is trained from scratch with NumPy
affine augmentation. Directional signs are never flipped.

**PyTorch CNN:** three double-convolution blocks with widths 16, 32 and 64,
each followed by pooling, then 128 dense units and 43 logits. It uses randomly
initialised weights, BatchNorm, modest affine augmentation and no pretrained
features. The unweighted and inverse-frequency-weighted runs share the same
architecture, seed and training budget. Only validation accuracy selects the
final model. Before opening the test set, validation additionally compares
probability averaging of the two already-required runs, and fixed one-pixel
translations (centre, left, right, up and down). A simpler strategy wins ties.
Validation also compares recomputing BatchNorm running statistics on clean
training images, with every weight held fixed. This uses no validation images
for fitting statistics. No larger backbone or pretrained model is introduced.

Convolution outputs and input/weight/bias gradients are checked independently
against `torch.nn.functional.conv2d`, including stride and padding. The complete
B1 MLP is also rebuilt in PyTorch; weights are copied, both use float64 and
training-mode BatchNorm, and both multiply by exactly the same dropout mask. A shared random upstream
gradient makes the differentiated scalar objective identical in both libraries.
The diagnostic above uses small dimensions. After training, the workflow also
copies the learned B1 weights and running statistics into PyTorch and checks both
outputs and gradients on seven actual training images. The cell below checks
the actual 3072-input, H-hidden, 43-output shape once your variant is known.
''')

code('''
fixture_cnn = nn.cnn(41)
from aml.train import torch_model
print('NumPy baseline CNN parameters:', sum(p.value.size for p in fixture_cnn.parameters()))
print('NumPy compact CNN parameters:', sum(p.value.size for p in nn.cnn_compact(3084).parameters()))
print('PyTorch CNN parameters:', sum(p.numel() for p in torch_model().parameters()))
del fixture_cnn
if V:
    full_check = torch_mlp_check(V['s'], hidden=V['H'], inputs=3072, classes=43)
    print('Actual-width MLP largest absolute difference:', max(full_check.values()))
else:
    print('Actual-variant MLP comparison: BLOCKED - student-ID digits required.')
''')

md('''
## Execute the fixed experiments

This is the expensive cell. No training run is silently shortened. The full recipe
uses the epoch counts shown in the configuration, checkpoints the best validation
model, logs every new run and measures every NumPy CNN epoch, including validation.
The under-three-minute requirement is assessed from actual epoch times on the
execution host and still needs verification on the student's laptop.

The target test accuracies are 82% for the NumPy MLP, 90% for the NumPy CNN, and
98.85% for the PyTorch model. A training recipe alone is not evidence that these
targets have been reached.
''')

code('''
if V and RUN_TRAINING:
    with Path('results/workflow-console.txt').open('a') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        run_status = execute(config)
    print(run_status)
elif not V:
    print('Training and geometry: BLOCKED - correct student-ID variant required.')
else:
    print('Training disabled; only existing measured outputs will be displayed.')
''')

code('''
for filename in ['overfit32_before_fix.json', 'overfit32.json', 'split_gap.json', 'cnn_timing.json']:
    path = Path('results') / filename
    print(filename, json.loads(path.read_text()) if path.exists() else 'NOT RUN')
if Path('results/trained_mlp_crosscheck.json').exists():
    trained_check = json.loads(Path('results/trained_mlp_crosscheck.json').read_text())
    print('Trained B1 weights on actual training images, largest PyTorch difference:', max(trained_check.values()))
for name in ['overfit32', 'overfit32_calibrated', 'mlp_track', 'mlp_random', 'numpy_cnn', 'numpy_cnn_affine', 'numpy_cnn_balanced', 'numpy_cnn_compact', 'torch_unweighted', 'torch_weighted']:
    if Path(f'results/{name}_history.json').exists():
        plot_history(name)
        plt.show()
    else:
        print(name + ': no measured learning curves yet')
''')

md('''
## B3 - class imbalance and mistakes

The five rarest classes are identified from training counts. The five weakest
classes are identified from the unweighted model's track-validation recall and
kept fixed for the weighted comparison. Reported balanced accuracy averages
per-class recall. This prevents frequent classes from hiding poor minority recall.

Rarity and difficulty are different properties. Frequency affects the evidence
available during training. Similar pictograms, tiny numbers, blur, exposure and
viewpoint can make even a frequent class difficult. The measured rare/weak overlap
is printed rather than assumed. Inverse-frequency weighting can improve rare-class
recall while reducing total accuracy, so both metrics are retained.
''')

code('''
if Path('results/imbalance.json').exists():
    display(Markdown(imbalance_markdown(json.loads(Path('results/imbalance.json').read_text()))))
    from IPython.display import Image as NotebookImage
    display(NotebookImage(filename='results/imbalance.png'))
else:
    print('Imbalance ablation: NOT RUN. No before/after recall claim is made.')

if Path('results/numpy_selection.json').exists():
    print('NumPy checkpoint selection:', json.loads(Path('results/numpy_selection.json').read_text()))
if Path('results/selection.json').exists():
    print('Pre-test validation selection:', json.loads(Path('results/selection.json').read_text()))

if Path('results/final_test.json').exists():
    final = json.loads(Path('results/final_test.json').read_text())
    targets_by_model = dict(mlp=0.82, numpy_cnn=0.90, torch_best=0.9885)
    for name, measurement in final['models'].items():
        threshold = targets_by_model.get(name, 0.9885)
        print(name, measurement, '| target:', threshold,
              '| reached:', measurement['accuracy'] >= threshold)
    test_images, test_labels, _ = load_data('test')
    if Path('results/torch_unweighted_test_predictions.npz').exists():
        with np.load('results/torch_unweighted_test_predictions.npz') as baseline_output:
            baseline_test_prediction = baseline_output['predictions']
        with np.load('results/torch_weighted_test_predictions.npz') as weighted_output:
            weighted_test_prediction = weighted_output['predictions']
        train_indices, _, _ = split_data(labels, tracks, V['s'])
        test_ablation, test_ablation_figure = imbalance_summary(labels[train_indices], test_labels,
            baseline_test_prediction, weighted_test_prediction, split='frozen final test', suffix='_test')
        display(Markdown(imbalance_markdown(test_ablation)))
        display(test_ablation_figure)
        plt.close(test_ablation_figure)
    with np.load('results/torch_best_test_predictions.npz') as output:
        figures, pairs = confusion_figures(test_images, test_labels, output['predictions'])
    for figure in figures:
        display(figure)
        plt.close(figure)
    print(json.dumps(pairs, indent=2))
else:
    print('Final test: NOT RUN. Accuracy targets and actual confusion pairs remain unverified.')
''')

md((ROOT / 'results/error_analysis.md').read_text() if (ROOT / 'results/error_analysis.md').exists() else 'Inspect the actual confusion images and complete their visual interpretation.')

md('''
## B4 - geometry of ReLU networks

The workflow trains the four requested make_moons models: widths 8, 32 and 128,
and two hidden layers of width 16. Data use 1000 samples, noise 0.2 and seed s.
Background colours encode categorical activation patterns, with no numerical
ordering of colours. Activation patterns are counted on a fixed 400 x 400 grid at epochs 0, 1, 5, 20
and the final epoch. Patterns are packed into bits without collisions.

For a chosen sampled region, substitute each active ReLU by the identity and
each inactive ReLU by zero. Propagating those fixed masks through the weight
matrices yields `output = x @ A + b`. The implementation verifies that equation
against **all** grid points in the most populated sampled region.

**Interpretation.** Wider layers provide more potential switching boundaries;
depth allows later boundaries to change across earlier regions. Training may
create, remove or move sampled patterns, so observed counts need not grow
monotonically. Grid counts are lower bounds within the displayed domain, not
exact global counts. Different patterns can also yield identical affine maps.
Universal approximation concerns representational capacity under suitable
width assumptions; these finite experiments do not prove it, and more regions
do not automatically mean better validation accuracy.
''')

code('''
if Path('results/geometry.json').exists():
    geometry = json.loads(Path('results/geometry.json').read_text())
    epochs = [row['epoch'] for row in next(iter(geometry.values()))['counts']]
    table = ['| Hidden widths | ' + ' | '.join('Epoch ' + str(e) for e in epochs) + ' | Validation |',
             '|---|' + '---:|' * (len(epochs) + 1)]
    for name, measurement in geometry.items():
        widths = '[' + name.removeprefix('moons_').replace('_', ', ') + ']'
        values = [widths] + [str(row['regions']) for row in measurement['counts']] + [f"{measurement['validation_accuracy']:.2%}"]
        table.append('| ' + ' | '.join(values) + ' |')
    display(Markdown('\\n'.join(table)))
    from aml.geometry import moons_model, affine_map, pattern_and_output
    from aml.train import load_numpy_state
    chosen = geometry['moons_16_16']
    chosen_model = load_numpy_state(moons_model((16, 16), np.random.default_rng(V['s'])), 'moons_16_16_weights')
    reference = np.array(chosen['affine_reference_point'])
    pattern, _ = pattern_and_output(chosen_model, reference[None])
    assert pattern[0].astype(int).tolist() == chosen['affine_pattern']
    A, offset = affine_map(chosen_model, reference)
    with np.load('results/moons_16_16_regions.npz') as region_data:
        gx, gy = np.meshgrid(region_data['axis_x'], region_data['axis_y'])
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        points = grid[region_data['regions'].ravel() == chosen['affine_region_id']]
    affine_error = float(np.max(np.abs(points @ A + offset - chosen_model.forward(points, False))))
    assert affine_error < 1e-10
    print('Chosen model: hidden widths [16, 16]; map returns two logits.')
    print('Reference point:', reference.tolist())
    print('Activation pattern:', chosen['affine_pattern'])
    print('A:', A.tolist())
    print('b:', offset.tolist())
    print('Verified grid points:', len(points), '| maximum affine error:', affine_error)
    figures = plot_geometry(V['s'] if V else 3084)
    plt.show()
else:
    print('Variant-specific moons training, region counts and affine-map verification: NOT RUN.')
''')

if (ROOT / 'results/conclusions.md').exists():
    md((ROOT / 'results/conclusions.md').read_text())

md('''
## C - experiment log and debugging evidence

Every training run writes a CSV row with the actual UTC timestamp, seed,
hyperparameters, validation score, duration and status. Numerical diagnostics
come from notebook cells and `results/checks.json`. An empty experiment table
means no training has occurred; it is not populated with illustrative scores.

Two workflow mistakes and one training diagnostic issue were found during this
AI-assisted drafting:

1. Random and track splits initially had different per-class image counts. A
   two-track synthetic example reserved 30 frames per class for track validation
   but 12 for random validation. The random split now matches track counts.
2. The protocol lock initially treated `run_final_test=False` versus `True` as a
   training-configuration change and rejected otherwise unchanged final evaluation.
   The lock now excludes that evaluation-only switch.

3. The 32-image diagnostic originally used slowly updated BatchNorm running
   statistics. It reached perfect training-mode accuracy but only 84.375% when
   evaluated using those statistics. Setting momentum to 1.0 for this single-batch
   diagnostic reached 100% evaluation accuracy at epoch 13. Both actual training
   histories are retained in the experiment log and notebook outputs.

A separate controlled 50-epoch run reproduces the previously discovered split
algorithm on the actual GTSRB training data. It is explicitly labelled as a later
reproduction, not an earlier historical training run. The next cell prints its
actual before/after training evidence and reproduces the fixed workflow regressions. Original failure traces are
stored in `results/bugs_before.txt`, and passing traces in `results/bugs_after.txt`.
The split issue and BatchNorm issue have actual training evidence. They arose
in this AI-assisted implementation; the student must personally understand and
authentically describe the debugging work rather than claim an invented experience.
''')

code('''
if Path('results/split_bug_training.json').exists():
    print('Controlled reproduction of the earlier split bug:', json.dumps(json.loads(Path('results/split_bug_training.json').read_text()), indent=2))
# Synthetic regression fixtures; these digits are not the student's variant.
from aml.workflow import training_protocol
fixture = dict(student_digits='0041', mlp_epochs=5, run_final_test=False)
first = training_protocol(fixture)
fixture['run_final_test'] = True
assert first == training_protocol(fixture)
fixture_labels = np.repeat([0, 1], 60)
fixture_tracks = np.array([f'{label}/{i // 30}' for label in [0, 1] for i in range(60)])
_, track_valid, _ = split_data(fixture_labels, fixture_tracks, 41)
_, random_valid, _ = split_data(fixture_labels, fixture_tracks, 41, track_safe=False)
assert np.array_equal(np.bincount(fixture_labels[track_valid]), np.bincount(fixture_labels[random_valid]))
print('Protocol-switch regression: PASS')
print('Matched validation class counts:', np.bincount(fixture_labels[track_valid]).tolist(), 'PASS')

log = Path('results/experiments.csv')
rows = list(csv.DictReader(log.open())) if log.exists() else []
if rows:
    display(Markdown(experiment_markdown(rows)))
else:
    print('Experiment log: no training runs yet.')
''')

md('''
## D - oral defense preparation

Practise explaining the shapes and cached values in every forward/backward method.
Explain why BatchNorm's input derivative depends on the entire batch, why inverted
dropout needs no rescaling at evaluation, and why overlapping convolution/pooling
windows require accumulating gradients.

For the live change, independently implement a requested new layer or loss feature,
then apply the same finite-difference check. Be ready to derive new numerical
examples on paper. This notebook cannot perform the individual oral defense.

## Submission status

The verified diagnostics support implementation correctness on the tested inputs.
They do not establish training accuracy, runtime targets or personal understanding.
The final test table states which thresholds are reached; a missed threshold
remains a limitation of this solution. Part A requires your
own handwritten scan. The Git requirement needs at least ten meaningful commits
across four genuine days. The repository is published at
https://github.com/R0onen/aml-assignment-1 with public visibility, as requested
by the student. The assignment requires a private repository shared with the
instructor; that access requirement remains to be checked.

## Appendix - prompts and AI use
''')

md((ROOT / 'AI_USAGE.md').read_text())
md('''
## References

- Assignment: Sunggat Aiymbay, *Advanced Machine Learning: Take-home assignment 1*,
  AML52-EN, dated 13 December 2026. B1/B3 acknowledge adaptation from dlcourse.ai
  under the MIT licence; this implementation was drafted independently here.
- J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, *Man vs. computer: Benchmarking
  machine learning algorithms for traffic sign recognition*, Neural Networks 32 (2012).
- NumPy, scikit-learn, Matplotlib, PyTorch and torchvision documentation for API
  semantics. No pretrained model or copied solution code is used.
''')

if (ROOT / 'PART_A.md').exists():
    supplement = (ROOT / 'PART_A.md').read_text()
    attachments = {}
    for filename in ['part_a_graph.png', 'part_a_regions.png']:
        supplement = supplement.replace(f'results/{filename}', f'attachment:{filename}')
        attachments[filename] = {'image/png': base64.b64encode((ROOT / 'results' / filename).read_bytes()).decode()}
    md(supplement)
    cells[-1]['attachments'] = attachments

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {'kernelspec': {'display_name': 'Python 3 (AML)', 'language': 'python', 'name': 'aml'},
                     'language_info': {'name': 'python', 'version': '3.12.12'}}
nbf.write(notebook, ROOT / 'assignment.ipynb')
print('Wrote', ROOT / 'assignment.ipynb', 'with', len(cells), 'cells')
