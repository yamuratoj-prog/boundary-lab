"""Запуск: python run.py

Обучает по маленькой нейросети на каждом наборе данных (75% обучение, 25% тест)
и сохраняет анимацию learning.gif.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from animate import render, train_all
from datasets import REGISTRY


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Анимация обучения нейросети на чистом NumPy")
    p.add_argument("--datasets", nargs="+", default=["spirals", "moons", "circles", "xor"],
                   choices=list(REGISTRY), help="какие наборы данных показать")
    p.add_argument("--epochs", type=int, default=2500)
    p.add_argument("--hidden", type=int, nargs="+", default=[24, 24], help="размеры скрытых слоёв")
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--l2", type=float, default=5e-4, help="сила L2-регуляризации")
    p.add_argument("--frames", type=int, default=50, help="число кадров анимации")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--points", type=int, default=500)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("images/learning.gif"))
    return p.parse_args()


def main() -> None:
    a = parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Обучение: {', '.join(a.datasets)} | слои {a.hidden} | {a.epochs} эпох")
    runs = train_all(a.datasets, a.epochs, a.hidden, a.lr, a.l2, a.frames, a.seed, a.points)

    print(f"\n{'набор':<10}{'потери':>9}{'обучение':>11}{'тест':>8}")
    for r in runs:
        loss, acc, test_acc = r.history[-1]
        print(f"{r.title:<10}{loss:>9.4f}{acc * 100:>10.1f}%{test_acc * 100:>7.1f}%")

    render(runs, a.out, a.fps, final_png=a.out.with_suffix(".png"))
    print(f"\nСохранено: {a.out} и {a.out.with_suffix('.png')} ({time.perf_counter() - t0:.1f} c)")


if __name__ == "__main__":
    main()
