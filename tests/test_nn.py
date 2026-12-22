import unittest
import numpy as np
import torch
from aml import nn


class OptimiserTests(unittest.TestCase):
    def test_bn_calibration_preserves_weights_and_original_model(self):
        from aml.train import recalibrate_batchnorm
        torch.manual_seed(3084)
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1), torch.nn.BatchNorm2d(2))
        weights = [p.detach().clone() for p in model.parameters()]
        calibrated = recalibrate_batchnorm(model, np.ones((8, 3, 32, 32), np.float32) * 0.5, 3084, 4)
        for before, after in zip(weights, calibrated.parameters()):
            self.assertTrue(torch.equal(before, after))
        self.assertTrue(torch.equal(model[1].running_mean, torch.zeros(2)))
        self.assertFalse(torch.equal(calibrated[1].running_mean, torch.zeros(2)))
        self.assertFalse(calibrated.training)

    def test_probability_averaging_and_translation_views(self):
        from aml.train import TorchPredictor, torch_predict
        torch.manual_seed(3084)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 43))
        constant = np.ones((2, 3, 32, 32), dtype=np.float32) * 0.2
        direct = torch_predict(model, constant)
        shifted = direct - direct.max(axis=1, keepdims=True)
        expected = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(np.exp(TorchPredictor([model]).predict(constant)), expected, atol=1e-7)
        # Translating a constant image with edge padding must preserve every probability.
        np.testing.assert_allclose(TorchPredictor([model], True).predict(constant),
                                   TorchPredictor([model]).predict(constant), atol=1e-7)

    def test_affine_sampler_matches_torch_grid_sample(self):
        from aml.data import affine_bilinear
        seed = 3084
        x = np.random.default_rng(seed).normal(size=(3, 2, 8, 9)).astype(np.float32)
        actual = affine_bilinear(x, np.random.default_rng(seed))
        rng = np.random.default_rng(seed)
        angle = rng.uniform(-15, 15, 3).astype(np.float32) * np.pi / 180
        scale = rng.uniform(0.9, 1.1, 3).astype(np.float32)
        shift = rng.uniform(-2, 2, (3, 2)).astype(np.float32)
        matrices = np.zeros((3, 2, 3), np.float32)
        # affine_grid works in normalised coordinates: account for rectangular aspect ratio.
        matrices[:, 0, 0] = np.cos(angle) / scale
        matrices[:, 0, 1] = np.sin(angle) / scale * 7 / 8
        matrices[:, 1, 0] = -np.sin(angle) / scale * 8 / 7
        matrices[:, 1, 1] = np.cos(angle) / scale
        matrices[:, 0, 2] = shift[:, 0] * 2 / 8
        matrices[:, 1, 2] = shift[:, 1] * 2 / 7
        grid = torch.nn.functional.affine_grid(torch.tensor(matrices), x.shape, align_corners=True)
        expected = torch.nn.functional.grid_sample(torch.tensor(x), grid, padding_mode='border', align_corners=True)
        np.testing.assert_allclose(actual, expected.numpy(), atol=4e-6, rtol=4e-6)

    def test_optimisers_match_torch_over_multiple_steps(self):
        rng = np.random.default_rng(41)
        for cls, reference in [(nn.SGD, torch.optim.SGD), (nn.Adam, torch.optim.Adam)]:
            values = rng.normal(size=(3, 4))
            p = nn.Param(values.copy())
            q = torch.tensor(values, requires_grad=True)
            settings = {'lr': 0.03}
            if cls is nn.SGD:
                settings['momentum'] = 0.9
            ours, theirs = cls([p], **settings), reference([q], **settings)
            for _ in range(5):
                gradient = rng.normal(size=values.shape)
                p.grad[:] = gradient
                q.grad = torch.tensor(gradient)
                ours.step()
                theirs.step()
                np.testing.assert_allclose(p.value, q.detach().numpy(), atol=1e-12, rtol=1e-12)

    def test_gradient_accumulation_and_clear(self):
        model = nn.Sequential(nn.FullyConnected(2, 3, np.random.default_rng(41), np.float64))
        model.forward(np.ones((4, 2)))
        model.backward(np.ones((4, 3)))
        first = [p.grad.copy() for p in model.parameters()]
        model.backward(np.ones((4, 3)))
        for p, grad in zip(model.parameters(), first):
            np.testing.assert_array_equal(p.grad, 2 * grad)
        model.zero_grad()
        for p in model.parameters():
            self.assertFalse(p.grad.any())

    def test_inverted_dropout_has_correct_expectation(self):
        layer = nn.Dropout(0.25, np.random.default_rng(41))
        x = np.ones((1000, 1000))
        self.assertAlmostEqual(float(layer.forward(x).mean()), 1, places=2)
        np.testing.assert_array_equal(layer.forward(x, False), x)


if __name__ == '__main__':
    unittest.main()
