"""Метод аналізу ієрархій (AHP / Сааті): ваги критеріїв та перевірка CR."""

from __future__ import annotations

import numpy as np

RI_TABLE = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def build_pairwise_matrix(values: np.ndarray, n: int | None = None) -> np.ndarray:
    """Будує матрицю n×n з верхнього трикутника (діагональ = 1)."""
    m = values.shape[0]
    if n is None:
        n = int((1 + (1 + 8 * m) ** 0.5) / 2)
    if n * (n - 1) // 2 != m:
        raise ValueError(
            f"Очікується {upper_triangle_size(n)} значень для {n} критеріїв, отримано {m}."
        )
    matrix = np.ones((n, n), dtype=float)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i, j] = values[idx]
            matrix[j, i] = 1.0 / values[idx]
            idx += 1
    return matrix


def geometric_mean_weights(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Середнє геометричне по рядках та нормалізовані ваги."""
    n = matrix.shape[0]
    geo_means = np.array([np.prod(matrix[i]) ** (1 / n) for i in range(n)])
    weights = geo_means / geo_means.sum()
    return geo_means, weights


def consistency_metrics(matrix: np.ndarray, weights: np.ndarray) -> dict:
    """λmax, CI, RI, CR для матриці парних порівнянь."""
    n = matrix.shape[0]
    col_sums = matrix.sum(axis=0)
    lambda_max = float(np.dot(weights, col_sums))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE.get(n, 1.49)
    cr = ci / ri if ri else 0.0
    return {
        "column_sums": col_sums,
        "lambda_max": lambda_max,
        "CI": ci,
        "RI": ri,
        "CR": cr,
        "is_consistent": cr <= 0.2,
    }


def analyze_pairwise_matrix(matrix: np.ndarray) -> dict:
    """Повний аналіз матриці парних порівнянь."""
    geo_means, weights = geometric_mean_weights(matrix)
    consistency = consistency_metrics(matrix, weights)
    return {
        "matrix": matrix,
        "geometric_means": geo_means,
        "weights": weights,
        **consistency,
    }


def upper_triangle_size(n: int) -> int:
    return n * (n - 1) // 2
