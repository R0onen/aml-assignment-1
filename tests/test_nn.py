import unittest
import numpy as np
import torch
from aml import nn


class OptimiserTests(unittest.TestCase):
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
