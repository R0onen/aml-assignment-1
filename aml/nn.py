"""Neural networks in NumPy. NCHW images; batch-first dense inputs."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Param:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.grad = np.zeros_like(self.value)


class Layer:
    def parameters(self):
        return []


class FullyConnected(Layer):
    def __init__(self, inputs, outputs, rng, dtype=np.float32):
        self.W = Param((rng.normal(size=(inputs, outputs)) * np.sqrt(2 / inputs)).astype(dtype))
        self.b = Param(np.zeros(outputs, dtype=dtype))

    def parameters(self):
        return [self.W, self.b]

    def forward(self, x, training=True):
        self.x = x
        return x @ self.W.value + self.b.value

    def backward(self, g):
        self.W.grad += self.x.T @ g
        self.b.grad += g.sum(axis=0)
        return g @ self.W.value.T


class ReLU(Layer):
    def forward(self, x, training=True):
        self.active = x > 0
        return np.maximum(x, 0)

    def backward(self, g):
        return g * self.active


class Dropout(Layer):
    def __init__(self, p, rng):
        if not 0 <= p < 1:
            raise ValueError('Drop probability must be in [0, 1).')
        self.p, self.rng = p, rng
        self.fixed_mask = None

    def forward(self, x, training=True):
        if not training:
            self.mask = np.ones_like(x)
        elif self.fixed_mask is not None:
            self.mask = self.fixed_mask
        else:
            self.mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1 - self.p)
        return x * self.mask

    def backward(self, g):
        return g * self.mask


class BatchNorm1d(Layer):
    def __init__(self, features, momentum=0.1, eps=1e-5, dtype=np.float32):
        self.gamma = Param(np.ones(features, dtype=dtype))
        self.beta = Param(np.zeros(features, dtype=dtype))
        self.mean = np.zeros(features, dtype=dtype)
        self.var = np.ones(features, dtype=dtype)
        self.momentum, self.eps = momentum, eps

    def parameters(self):
        return [self.gamma, self.beta]

    def forward(self, x, training=True):
        self.training = training
        if training:
            mean, var = x.mean(axis=0), x.var(axis=0)
            self.mean = (1 - self.momentum) * self.mean + self.momentum * mean
            # PyTorch stores the unbiased estimate in its running variance.
            unbiased = var * len(x) / (len(x) - 1) if len(x) > 1 else var
            self.var = (1 - self.momentum) * self.var + self.momentum * unbiased
        else:
            mean, var = self.mean, self.var
        self.inv = 1 / np.sqrt(var + self.eps)
        self.xhat = (x - mean) * self.inv
        return self.gamma.value * self.xhat + self.beta.value

    def backward(self, g):
        self.gamma.grad += (g * self.xhat).sum(axis=0)
        self.beta.grad += g.sum(axis=0)
        q = g * self.gamma.value
        if not self.training:
            return q * self.inv
        return self.inv * (q - q.mean(axis=0) - self.xhat * (q * self.xhat).mean(axis=0))


class Flatten(Layer):
    def forward(self, x, training=True):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, g):
        return g.reshape(self.shape)


class BatchNorm2d(BatchNorm1d):
    """Reuse the checked 1-D normalisation over the N, H and W dimensions."""
    def forward(self, x, training=True):
        self.image_shape = x.shape
        n, c, h, w = x.shape
        rows = x.transpose(0, 2, 3, 1).reshape(-1, c)
        y = super().forward(rows, training)
        return y.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def backward(self, g):
        n, c, h, w = self.image_shape
        rows = g.transpose(0, 2, 3, 1).reshape(-1, c)
        dx = super().backward(rows)
        return dx.reshape(n, h, w, c).transpose(0, 3, 1, 2)


def im2col(x, kernel, stride, padding):
    x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    windows = sliding_window_view(x, (kernel, kernel), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride]
    n, c, h, w, _, _ = windows.shape
    return windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * kernel * kernel), (h, w)


def col2im(cols, shape, kernel, stride, padding, output_hw):
    n, c, h, w = shape
    oh, ow = output_hw
    windows = cols.reshape(n, oh, ow, c, kernel, kernel).transpose(0, 3, 1, 2, 4, 5)
    result = np.zeros((n, c, h + 2 * padding, w + 2 * padding), dtype=cols.dtype)
    # Only kernel offsets are looped over; each operation covers every image/pixel.
    for i in range(kernel):
        for j in range(kernel):
            result[:, :, i:i + oh * stride:stride, j:j + ow * stride:stride] += windows[..., i, j]
    return result[:, :, padding:padding + h, padding:padding + w]


class Conv2d(Layer):
    def __init__(self, inputs, outputs, kernel, rng, stride=1, padding=0, dtype=np.float32):
        self.kernel, self.stride, self.padding = kernel, stride, padding
        self.W = Param((rng.normal(size=(outputs, inputs, kernel, kernel)) *
                        np.sqrt(2 / (inputs * kernel * kernel))).astype(dtype))
        self.b = Param(np.zeros(outputs, dtype=dtype))

    def parameters(self):
        return [self.W, self.b]

    def forward(self, x, training=True):
        self.shape = x.shape
        self.cols, self.hw = im2col(x, self.kernel, self.stride, self.padding)
        y = self.cols @ self.W.value.reshape(len(self.b.value), -1).T + self.b.value
        return y.reshape(len(x), *self.hw, -1).transpose(0, 3, 1, 2)

    def backward(self, g):
        rows = g.transpose(0, 2, 3, 1).reshape(-1, len(self.b.value))
        self.W.grad += (rows.T @ self.cols).reshape(self.W.value.shape)
        self.b.grad += rows.sum(axis=0)
        return col2im(rows @ self.W.value.reshape(len(self.b.value), -1), self.shape,
                      self.kernel, self.stride, self.padding, self.hw)


class MaxPool2d(Layer):
    def __init__(self, kernel=2, stride=2):
        self.kernel, self.stride = kernel, stride

    def forward(self, x, training=True):
        self.shape = x.shape
        n, c, h, w = x.shape
        cols, self.hw = im2col(x.reshape(n * c, 1, h, w), self.kernel, self.stride, 0)
        self.argmax = cols.argmax(axis=1)
        return cols[np.arange(len(cols)), self.argmax].reshape(n, c, *self.hw)

    def backward(self, g):
        n, c, h, w = self.shape
        cols = np.zeros((g.size, self.kernel ** 2), dtype=g.dtype)
        cols[np.arange(g.size), self.argmax] = g.ravel()
        return col2im(cols, (n * c, 1, h, w), self.kernel, self.stride, 0, self.hw).reshape(self.shape)


class Sequential(Layer):
    def __init__(self, *layers):
        self.layers = list(layers)

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.grad.fill(0)

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g


def softmax_with_cross_entropy(logits, targets):
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(len(targets)), targets].mean()
    grad = np.exp(log_probs)
    grad[np.arange(len(targets)), targets] -= 1
    return float(loss), grad / len(targets)


def l2(parameters, strength):
    loss = 0.0
    for p in parameters:
        if p.value.ndim > 1:  # Regularise weights, not biases or BN parameters.
            loss += 0.5 * strength * float(np.sum(p.value ** 2))
            p.grad += strength * p.value
    return loss


class SGD:
    def __init__(self, parameters, lr=0.01, momentum=0.9):
        self.parameters, self.lr, self.momentum = list(parameters), lr, momentum
        self.velocity = [np.zeros_like(p.value) for p in self.parameters]

    def step(self):
        for p, v in zip(self.parameters, self.velocity):
            v *= self.momentum
            v += p.grad
            p.value -= self.lr * v


class Adam:
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        self.parameters, self.lr, self.betas, self.eps = list(parameters), lr, betas, eps
        self.m = [np.zeros_like(p.value) for p in self.parameters]
        self.v = [np.zeros_like(p.value) for p in self.parameters]
        self.t = 0

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.parameters, self.m, self.v):
            m *= b1
            m += (1 - b1) * p.grad
            v *= b2
            v += (1 - b2) * p.grad ** 2
            p.value -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + self.eps)


def cosine_lr(initial, epoch, epochs):
    return initial * (0.02 + 0.98 * (1 + np.cos(np.pi * epoch / max(1, epochs - 1))) / 2)


def mlp(hidden, seed, inputs=3072, classes=43, dropout=0.2, dtype=np.float32):
    rng = np.random.default_rng(seed)
    return Sequential(FullyConnected(inputs, hidden, rng, dtype), BatchNorm1d(hidden, dtype=dtype),
                      ReLU(), Dropout(dropout, rng), FullyConnected(hidden, hidden, rng, dtype),
                      BatchNorm1d(hidden, dtype=dtype), ReLU(), FullyConnected(hidden, classes, rng, dtype))


def cnn(seed):
    rng = np.random.default_rng(seed)
    return Sequential(Conv2d(3, 12, 5, rng, padding=2), ReLU(), MaxPool2d(),
                      Conv2d(12, 24, 3, rng, padding=1), ReLU(), MaxPool2d(), Flatten(),
                      FullyConnected(24 * 8 * 8, 128, rng), ReLU(), FullyConnected(128, 43, rng))


def cnn_compact(seed):
    rng = np.random.default_rng(seed)
    layers, channels = [], 3
    for width in (16, 32, 64):
        layers.extend([Conv2d(channels, width, 3, rng, padding=1), BatchNorm2d(width),
                       ReLU(), MaxPool2d()])
        channels = width
    return Sequential(*layers, Flatten(), FullyConnected(64 * 4 * 4, 128, rng),
                      BatchNorm1d(128), ReLU(), Dropout(0.1, rng), FullyConnected(128, 43, rng))
