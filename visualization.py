"""Пелюсткові діаграми для лабораторної роботи 5."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _radar_plot(
    labels: list[str],
    series: dict[str, list[float]],
    title: str,
    output_path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for name, values in series.items():
        data = values + values[:1]
        ax.plot(angles, data, linewidth=2, label=name)
        ax.fill(angles, data, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_criteria_weights(
    criteria_labels: list[str],
    weights: np.ndarray,
    output_dir: Path,
) -> Path:
    """Рис.1 — вагові коефіцієнти критеріїв."""
    path = output_dir / "fig1_criteria_weights.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(criteria_labels, weights, color="#4472C4")
    ax.set_ylabel("Вага критерію")
    ax.set_title("Діаграма вагових коефіцієнтів критеріїв")
    ax.set_ylim(0, max(weights) * 1.2)
    for bar, w in zip(bars, weights):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{w:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_quality_radar(
    tickers: list[str],
    quality_scores: pd.Series,
    output_dir: Path,
) -> Path:
    """Рис.2 — інтегральні показники якості."""
    path = output_dir / "fig2_quality_scores.png"
    labels = tickers
    max_q = max(quality_scores.max(), 1.0)
    series = {t: [quality_scores[t] / max_q * 7] * len(labels) for t in tickers}

    # Окремий bar chart зручніший для одного скалярного Q на актив
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(tickers, quality_scores.values, color=["#ED7D31", "#70AD47", "#5B9BD5"][: len(tickers)])
    ax.set_ylabel("Інтегральний показник Q")
    ax.set_title("Інтегральні показники якості активів")
    for i, q in enumerate(quality_scores.values):
        ax.text(i, q + 0.05, f"{q:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_asset_characteristics_radar(
    criteria_labels: list[str],
    scaled_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Рис.3 — характеристики активів за критеріями (0–7)."""
    path = output_dir / "fig3_asset_characteristics.png"
    series = {ticker: scaled_df.loc[ticker].tolist() for ticker in scaled_df.index}
    _radar_plot(criteria_labels, series, "Пелюсткова діаграма характеристик активів", path, ylim=(0, 7))
    return path


def plot_criteria_values_radar(
    criteria_labels: list[str],
    scaled_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Рис.4 — значення критеріїв (транспонований вигляд)."""
    path = output_dir / "fig4_criteria_values.png"
    series = {}
    for i, label in enumerate(criteria_labels):
        cid = scaled_df.columns[i]
        series[label] = scaled_df[cid].tolist()
    tickers = scaled_df.index.tolist()
    _radar_plot(tickers, series, "Пелюсткова діаграма значень критеріїв", path, ylim=(0, 7))
    return path


def generate_all_charts(
    criteria_labels: list[str],
    weights: np.ndarray,
    scaled_df: pd.DataFrame,
    quality_scores: pd.Series,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_criteria_weights(criteria_labels, weights, output_dir),
        plot_quality_radar(scaled_df.index.tolist(), quality_scores, output_dir),
        plot_asset_characteristics_radar(criteria_labels, scaled_df, output_dir),
        plot_criteria_values_radar(criteria_labels, scaled_df, output_dir),
    ]
