# Advanced Machine Learning - assignment 1

A small NumPy library, a reproducible experiment workflow, and one self-contained
English notebook. Repository owner: **Yernur Kazhyakpar**. See [AI_USAGE.md](AI_USAGE.md)
for the substantial AI assistance used in this reference draft.

**Current status: diagnostic draft, not a completed submission.** The student's
last four ID digits have not been provided. No personal-variant training, geometry
experiment or final test has been run. Accuracy targets are unverified.

## Structure

| File | Purpose |
|---|---|
| `assignment.ipynb` | Self-contained English notebook, including module source |
| `assignment.pdf` | Export of the executed diagnostic notebook |
| `aml/nn.py` | NumPy layers, loss, optimisers and two model builders |
| `aml/data.py` | Official GTSRB loading, matched splits and augmentation |
| `aml/checks.py` | Finite differences and independent PyTorch comparisons |
| `aml/train.py` | Training, CSV logging, checkpoints and final evaluation |
| `aml/geometry.py` | Moons experiments, activation regions and affine maps |
| `aml/report.py` | Figures generated from actual outputs |
| `aml/workflow.py` | A single orchestrator, used from notebook and CLI |

## Run

Use Python 3.12. A CPU-only installation is sufficient:

```sh
python -m venv .venv
.venv/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

Open `assignment.ipynb`, set `STUDENT_DIGITS` to **your own** last four digits,
and select **Restart and run all**. The notebook writes its source modules locally,
so the `.ipynb` can run independently of this repository. GTSRB downloads on demand.
Set `RUN_TRAINING = True` to train; checkpoints are reused on subsequent executions.

Alternatively, set `student_digits` in `config.json` and use:

```sh
.venv/bin/python -m aml.workflow --digits YOUR_FOUR_DIGITS
```

Only after validation-based model selection is frozen, add `--final-test` for the
single final evaluation. The configuration switch is deliberately separate from
training. `results/final_test.json` prevents silent replacement of test results.
Every actual training run is logged in `results/experiments.csv`. A different
variant or training configuration requires archiving the old `results/` directory.
Do not tune model choices after looking at the final test.

Checks:

```sh
MPLCONFIGDIR="$PWD/tmp/matplotlib" XDG_CACHE_HOME="$PWD/tmp/cache" .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m aml.checks
```

To execute and export the notebook from the command line after editing its
configuration cell:

```sh
.venv/bin/python tools/run_notebook.py
.venv/bin/python tools/export_notebook.py
```

The exporter embeds DejaVu fonts from `/usr/share/fonts/truetype/dejavu` and
uses ReportLab; no browser service or LaTeX installation is needed. To append
your personally handwritten Part A scan:

```sh
.venv/bin/python tools/append_handwritten.py YOUR_SCAN.pdf
```

## Models

- B1: the required `FC(H)-BN-ReLU-Dropout-FC(H)-BN-ReLU-FC(43)`, with `H=100+10*d`.
- B2: `Conv(3,12,5)-ReLU-Pool-Conv(12,24,3)-ReLU-Pool-FC(128)-ReLU-FC(43)`.
- B3: three small double-convolution blocks with widths 16, 32, 64, then `FC(128)-FC(43)`.

All models train from scratch. Small architecture alone does not guarantee the
assignment's 82%, 90%, and 98.85% test thresholds. Actual final metrics determine
whether a threshold is met. CNN epoch time is measured on the execution host;
the laptop requirement also needs verification on the student's laptop.

## Submission requirements still requiring the student

- Provide the correct variant, run the experiments, and inspect the real errors.
- Write Part A personally by hand, scan it, and append it to the PDF.
- Document personal debugging work using the evidence required by Part C.
- Obtain at least four genuine Git activity dates; today's commits do not meet that requirement.
- Create a private repository and share it with the instructor. The connected token
  currently refuses `CreateRepository`; the local repository is ready to push.
- Review the AI-use policy, retain the disclosure, and prepare for the oral defense.

For a user-created empty private repository:

```sh
git remote add origin https://github.com/R0onen/REPOSITORY_NAME.git
git push -u origin main
```

The source is an original AI-assisted draft; no external solution code was copied.
GTSRB is credited to J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel,
*Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*,
Neural Networks 32 (2012). Data are loaded through torchvision as required.
