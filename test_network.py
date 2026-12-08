"""Проверки сети. Запуск: python test_network.py (или pytest, если он установлен)."""
import numpy as np

from datasets import REGISTRY
from network import MLP


def test_gradients_match_numerical():
    """Аналитические градиенты backprop совпадают с численными (метод конечных разностей)."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 2))
    y = (rng.random((12, 1)) > 0.5).astype(float)
    net = MLP([2, 5, 4, 1], seed=1)
    _, grads = net.gradients(X, y)
    eps = 1e-6
    for p, g in zip(net.params, grads):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps; up = net.loss(y, net.predict_proba(X))
            p[idx] = old - eps; down = net.loss(y, net.predict_proba(X))
            p[idx] = old
            assert abs((up - down) / (2 * eps) - g[idx]) < 1e-6


def test_learns_xor():
    X, y = REGISTRY["xor"][1](300, seed=0)
    net = MLP([2, 8, 8, 1], lr=0.03, seed=0)
    for _ in range(600):
        net.train_step(X, y)
    assert net.accuracy(X, y) > 0.95


def test_loss_decreases():
    X, y = REGISTRY["moons"][1](300, seed=0)
    net = MLP([2, 12, 1], seed=0)
    first, _ = net.train_step(X, y)
    for _ in range(200):
        last, _ = net.train_step(X, y)
    assert last < first


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
