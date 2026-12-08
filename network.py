"""Полносвязная нейросеть на чистом NumPy: прямой проход, backprop и оптимизатор Adam."""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class MLP:
    """Бинарный классификатор: скрытые слои с tanh, на выходе сигмоида.

    Функция потерь: бинарная кросс-энтропия. Градиент по логиту выходного слоя
    сокращается до (p - y) / n, поэтому backprop здесь короткий и устойчивый.
    """

    def __init__(self, sizes: list[int], lr: float = 0.02, seed: int = 0, l2: float = 0.0):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.l2 = l2  # коэффициент L2-регуляризации (weight decay)
        self.W = [rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, b)) for b in sizes[1:]]
        # состояние Adam
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._t = 0

    @property
    def params(self) -> list[np.ndarray]:
        """Все параметры в порядке W0, b0, W1, b1, ... (списки изменяются на месте)."""
        return [p for pair in zip(self.W, self.b) for p in pair]

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        activations = [X]
        a = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = _sigmoid(z) if i == last else np.tanh(z)
            activations.append(a)
        return a, activations

    @staticmethod
    def loss(y: np.ndarray, p: np.ndarray) -> float:
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def gradients(self, X: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """Потери и градиенты по всем параметрам (в порядке self.params)."""
        p, acts = self.forward(X)
        n = len(X)
        dz = (p - y) / n
        grads: list[np.ndarray] = []
        for i in range(len(self.W) - 1, -1, -1):
            grads.insert(0, dz.sum(axis=0, keepdims=True))   # db
            grads.insert(0, acts[i].T @ dz + self.l2 * self.W[i])  # dW (+ L2)
            if i > 0:
                dz = (dz @ self.W[i].T) * (1.0 - acts[i] ** 2)  # производная tanh
        return self.loss(y, p), grads

    def _adam(self, grads: list[np.ndarray], b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8) -> None:
        self._t += 1
        for p, g, m, v in zip(self.params, grads, self._m, self._v):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            m_hat = m / (1 - b1 ** self._t)
            v_hat = v / (1 - b2 ** self._t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def train_step(self, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Один шаг обучения на всём наборе. Возвращает (потери, точность)."""
        loss, grads = self.gradients(X, y)
        self._adam(grads)
        return loss, self.accuracy(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.predict_proba(X) >= 0.5) == (y >= 0.5)))
