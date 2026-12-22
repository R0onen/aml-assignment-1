# Bugs observed during AI-assisted development

These are real issues in the implementation drafted during this session, not
claims about the student's personal experience. The split-size bug was first
caught by a regression test and later reproduced in a clearly labelled training
experiment using the original algorithm. The BatchNorm issue has original and
corrected training histories. All experiment dates are actual dates; the later
reproduction is not presented as an earlier historical run. The student must
understand and authentically describe the debugging work.

## Different validation class sizes confounded the leakage comparison

The initial random split rounded 20% of images independently of the track split.
Track splitting rounds whole signs, so the two methods could reserve different
numbers of images. A synthetic regression with two 30-frame tracks per class
produced class counts `[30, 30]` for the track validation set and `[12, 12]` for the
random validation set. Comparing their accuracy would confound leakage with the
amount of training data.

The random split now uses the exact per-class validation counts from the track split.
The same assertion passes. A later controlled 50-epoch MLP reproduction on GTSRB
uses 21,312/5,328 training/validation images with the old algorithm, versus
21,360/5,280 after matching the track split. The corresponding best accuracies
are recorded in `results/split_bug_training.json` and both histories are logged.
The validation samples differ, so these scores do not estimate a causal accuracy
benefit of the fix. Full failure and success traces are in
`results/bugs_before.txt` and `results/bugs_after.txt`.

## Final-test permission incorrectly changed the training protocol

The protocol lock originally included `run_final_test`. Switching it from `false`
to `true` after training made the settings unequal and would reject final evaluation
despite unchanged training settings. The regression reported `False != True` in
otherwise identical protocol dictionaries.

The lock now excludes this evaluation-only switch. Changing the variant or training
hyperparameters still changes the lock; authorising the final test no longer does.
The before/after regression output records both failures becoming passes.

## Single-batch overfit diagnostic retained initial BatchNorm statistics

In the real variant-3084 run, training-mode accuracy reached 100%, while the
checkpoint's evaluation-mode accuracy was only 84.375% after 20 updates. The
diagnostic used the ordinary BatchNorm momentum 0.1, mixing the tiny batch's
statistics with initial running statistics. This confused an overfit check with
running-statistic warm-up.

For this 32-image-only diagnostic, momentum is now 1.0. Repeating the same seeded
20-epoch experiment reaches 100% evaluation accuracy at epoch 13. Both runs are
logged, and `overfit32_history.json`, `overfit32_calibrated_history.json` and the
before/after JSON summaries preserve the actual measured evidence. The general
BatchNorm implementation and normal training momentum remain unchanged.
