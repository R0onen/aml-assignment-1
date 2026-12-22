## Conclusions for B1-B4

- **B1:** the required NumPy MLP reaches 83.97% test accuracy, meeting 82%.
  Layer and full-model gradient checks pass. The 32-image diagnostic reaches
  100% evaluation accuracy on its training images by epoch 13. The matched
  random/track validation gap is 12.97 percentage points, demonstrating leakage.
- **B2:** the selected three-block NumPy CNN has 160,811 parameters and reaches
  91.17% test accuracy, meeting 90%. Convolution outputs and gradients agree
  with PyTorch within the required tolerance. The largest measured CNN epoch,
  including validation, takes 95.70 seconds on this host. The host has a two-core
  CPU quota; timing on the student's own laptop still needs checking.
- **B3:** copying the learned B1 weights into PyTorch passes the float64 comparison.
  The validation-selected probability mean with five translations reaches 99.24%
  track-validation accuracy but 98.15% test accuracy. **The 98.85% test target is
  not met.** This difference shows that a strong validation result does not
  guarantee the same test result. Class weighting produces mixed recall changes.
- **B4:** final sampled region counts are 24, 334, 3894 and 385 for widths 8, 32,
  128 and 16+16. Every model has fewer patterns at the end than at an earlier
  peak. More regions do not improve the observed validation score: width 8
  reaches 97%, and the other models reach 96.5%. The chosen two-layer model's
  affine map is independently checked on 16,613 grid points after loading its
  saved weights; the maximum discrepancy is about 1.4e-14.

The plotted training loss includes explicit L2 for NumPy models. PyTorch plots
show cross-entropy, with class weights in the weighted training run; AdamW applies
weight decay separately. Validation loss is unweighted cross-entropy.
