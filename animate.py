"""Запись обучения и сборка анимации: как граница решений меняется от эпохи к эпохе."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from datasets import REGISTRY
from network import MLP

BG, PANEL, FG = "#10131c", "#171b27", "#e8eaf2"
CMAP = LinearSegmentedColormap.from_list("lab", ["#ff6b6b", "#2a2f45", "#4dd0e1"])
POINT = {0: "#ff3b3b", 1: "#00b8d4"}
GRID = 110


@dataclass
class Run:
    key: str
    title: str
    X: np.ndarray
    y: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray
    net: MLP
    frames: list[int]
    snapshots: list[np.ndarray] = field(default_factory=list)
    history: list[tuple[float, float, float]] = field(default_factory=list)


def frame_schedule(epochs: int, n_frames: int) -> list[int]:
    """Кадры идут чаще в начале, где граница меняется быстрее всего."""
    pts = np.unique(np.round(np.geomspace(1, epochs, n_frames)).astype(int))
    return [0] + pts.tolist()


def train_all(keys: list[str], epochs: int, hidden: list[int], lr: float, l2: float,
              n_frames: int, seed: int, n_points: int) -> list[Run]:
    runs = []
    for i, key in enumerate(keys):
        title, maker = REGISTRY[key]
        X, y = maker(n_points, seed=seed + i)
        cut = int(len(X) * 0.75)
        order = np.random.default_rng(seed + i).permutation(len(X))
        tr, te = order[:cut], order[cut:]
        net = MLP([2, *hidden, 1], lr=lr, seed=seed + i, l2=l2)
        runs.append(Run(key, title, X[tr], y[tr], X[te], y[te], net, frame_schedule(epochs, n_frames)))

    lim = 1.55
    gx, gy = np.meshgrid(np.linspace(-lim, lim, GRID), np.linspace(-lim, lim, GRID))
    grid = np.c_[gx.ravel(), gy.ravel()]

    for run in runs:
        want = set(run.frames)
        loss, acc = run.net.loss(run.y, run.net.predict_proba(run.X)), run.net.accuracy(run.X, run.y)
        for epoch in range(epochs + 1):
            if epoch in want:
                z = run.net.predict_proba(grid).reshape(GRID, GRID)
                run.snapshots.append(z)
                run.history.append((loss, acc, run.net.accuracy(run.Xte, run.yte)))
            if epoch < epochs:
                loss, acc = run.net.train_step(run.X, run.y)
    return runs


def compress_gif(path: Path, colors: int = 48) -> None:
    """Уменьшает размер GIF: общая палитра из ограниченного числа цветов и оптимизация кадров."""
    with Image.open(path) as im:
        frames, durations = [], []
        for i in range(im.n_frames):
            im.seek(i)
            durations.append(im.info.get("duration", 80))
            frames.append(im.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)


def render(runs: list[Run], out: Path, fps: int, final_png: Path | None = None) -> None:
    plt.rcParams.update({"font.size": 11, "text.color": FG, "axes.titleweight": "bold"})
    cols = 2
    rows = (len(runs) + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8.0, 4.1 * rows), facecolor=BG)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, wspace=0.06, hspace=0.18)
    axes = np.atleast_1d(axes).ravel()
    lim = 1.55

    images, labels = [], []
    for ax, run in zip(axes, runs):
        ax.set_facecolor(PANEL)
        im = ax.imshow(run.snapshots[0], extent=(-lim, lim, -lim, lim), origin="lower",
                       cmap=CMAP, vmin=0, vmax=1, interpolation="bilinear", alpha=0.95)
        for cls in (0, 1):
            m = run.y.ravel() == cls
            ax.scatter(run.X[m, 0], run.X[m, 1], s=16, c=POINT[cls], edgecolors="white", linewidths=0.3)
            mt = run.yte.ravel() == cls   # тестовые точки: пустые кружки, сеть их не видела
            ax.scatter(run.Xte[mt, 0], run.Xte[mt, 1], s=22, facecolors="none",
                       edgecolors=POINT[cls], linewidths=1.3)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#2a2f45")
        ax.set_title(run.title, color=FG, fontsize=12, pad=6)
        labels.append(ax.text(0.03, 0.04, "", transform=ax.transAxes, fontsize=8, color=FG,
                              bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec="none", alpha=0.8)))
        images.append(im)
    for ax in axes[len(runs):]:
        ax.axis("off")

    suptitle = fig.suptitle("", fontsize=15, fontweight="bold", color=FG, y=0.965)
    n_frames = len(runs[0].frames)

    def update(i: int):
        epoch = runs[0].frames[i]
        suptitle.set_text(f"Нейросеть учится  ·  эпоха {epoch}")
        for im, lab, run in zip(images, labels, runs):
            im.set_data(run.snapshots[i])
            loss, acc, test_acc = run.history[i]
            lab.set_text(f"потери {loss:.3f}   обучение {acc * 100:4.1f}%   тест {test_acc * 100:4.1f}%")
        return images + labels + [suptitle]

    # последние кадры дублируем, чтобы результат успели рассмотреть
    order = list(range(n_frames)) + [n_frames - 1] * (fps * 2)
    anim = FuncAnimation(fig, lambda k: update(order[k]), frames=len(order), blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), savefig_kwargs={"facecolor": BG})
    compress_gif(out)
    if final_png:
        update(n_frames - 1)
        fig.savefig(final_png, dpi=140, facecolor=BG)
    plt.close(fig)
