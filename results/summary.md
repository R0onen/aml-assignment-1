## Measured final results

| Model | Test accuracy | Target | Result |
|---|---:|---:|---|
| NumPy MLP, H=140 | 83.97% | 82.00% | Met |
| NumPy CNN, 160,811 parameters | 91.17% | 90.00% | Met |
| PyTorch: two small CNNs, five views | 98.15% | 98.85% | NOT MET |

All scores use the same frozen 12,630-image test set. The PyTorch 98.85% target was not reached. No model was tuned using test feedback. Frozen weights, predictions and the selected strategy are unchanged.
