"""Игрушечные двумерные наборы данных, на которых хорошо видна граница решений."""
from __future__ import annotations

import numpy as np


def spirals(n: int = 400, noise: float = 0.18, seed: int = 0):
    rng = np.random.default_rng(seed)
    half = n // 2
    t = np.sqrt(rng.uniform(0.04, 1.0, half)) * 3.2 * np.pi
    arm = np.stack([t * np.cos(t), t * np.sin(t)], axis=1) / (3.2 * np.pi)
    X = np.vstack([arm, -arm]) + rng.normal(0, noise * 0.35, (2 * half, 2))
    y = np.r_[np.zeros(half), np.ones(half)]
    return X, y.reshape(-1, 1)


def moons(n: int = 400, noise: float = 0.12, seed: int = 0):
    rng = np.random.default_rng(seed)
    half = n // 2
    a = rng.uniform(0, np.pi, half)
    upper = np.stack([np.cos(a), np.sin(a)], axis=1)
    lower = np.stack([1 - np.cos(a), 0.5 - np.sin(a)], axis=1)
    X = np.vstack([upper, lower]) + rng.normal(0, noise, (2 * half, 2))
    X = (X - X.mean(axis=0)) / 0.9
    y = np.r_[np.zeros(half), np.ones(half)]
    return X, y.reshape(-1, 1)


def circles(n: int = 400, noise: float = 0.06, seed: int = 0):
    rng = np.random.default_rng(seed)
    half = n // 2
    a = rng.uniform(0, 2 * np.pi, (2, half))
    outer = np.stack([np.cos(a[0]), np.sin(a[0])], axis=1)
    inner = 0.45 * np.stack([np.cos(a[1]), np.sin(a[1])], axis=1)
    X = np.vstack([outer, inner]) + rng.normal(0, noise, (2 * half, 2))
    y = np.r_[np.zeros(half), np.ones(half)]
    return X * 1.1, y.reshape(-1, 1)


def xor(n: int = 400, noise: float = 0.18, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)
    X = X + rng.normal(0, noise * 0.25, X.shape)
    return X, y.reshape(-1, 1)


REGISTRY = {
    "spirals": ("Спирали", spirals),
    "moons": ("Луны", moons),
    "circles": ("Круги", circles),
    "xor": ("XOR", xor),
}
