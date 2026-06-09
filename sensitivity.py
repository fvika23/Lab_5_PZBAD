"""Аналіз чутливості ваг критеріїв до зміни лідера рейтингу."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quality_with_adjusted_weight(
    base_weights: np.ndarray,
    scaled_df: pd.DataFrame,
    criteria_ids: list[str],
    criterion_index: int,
    new_weight: float,
) -> pd.Series:
    """
    Змінює вагу одного критерію, перерозподіляючи різницю пропорційно між іншими.
    Q_j перераховується з новими вагами.
    """
    weights = base_weights.copy()
    old = weights[criterion_index]
    delta = new_weight - old
    weights[criterion_index] = new_weight

    others = [i for i in range(len(weights)) if i != criterion_index]
    other_sum = weights[others].sum()
    if other_sum <= 0:
        raise ValueError("Сума інших ваг дорівнює нулю — неможливо перерозподілити.")

    for i in others:
        weights[i] -= delta * (weights[i] / other_sum)

    weights = np.clip(weights, 0, None)
    if weights.sum() == 0:
        weights = base_weights.copy()
    else:
        weights /= weights.sum()

    scores = {}
    for ticker in scaled_df.index:
        q = sum(weights[i] * scaled_df.loc[ticker, criteria_ids[i]] for i in range(len(criteria_ids)))
        scores[ticker] = q
    return pd.Series(scores)


def find_weight_change_for_leader_swap(
    criterion_index: int,
    criterion_name: str,
    base_weights: np.ndarray,
    scaled_df: pd.DataFrame,
    criteria_ids: list[str],
    quality_scores: pd.Series,
    step: float = 0.0001,
) -> dict:
    """
    Визначає, наскільки потрібно змінити вагу критерію,
    щоб лідер поступився місцем другому активу.
    """
    ranked = quality_scores.sort_values(ascending=False)
    leader = ranked.index[0]
    runner_up = ranked.index[1]
    leader_idx = list(scaled_df.index).index(leader)
    runner_idx = list(scaled_df.index).index(runner_up)

    leader_score = ranked.iloc[0]
    runner_score = ranked.iloc[1]
    current_weight = float(base_weights[criterion_index])

    # Збільшення ваги критерію, де лідер сильніший за другого
    leader_criterion_score = scaled_df.loc[leader, criteria_ids[criterion_index]]
    runner_criterion_score = scaled_df.loc[runner_up, criteria_ids[criterion_index]]
    favors_leader = leader_criterion_score >= runner_criterion_score

    direction = "decrease" if favors_leader else "increase"
    low, high = (0.0, current_weight) if favors_leader else (current_weight, 1.0)

    def leader_still_first(w: float) -> bool:
        scores = quality_with_adjusted_weight(base_weights, scaled_df, criteria_ids, criterion_index, w)
        best = scores.idxmax()
        return best == leader

    if not leader_still_first(low if favors_leader else high):
        threshold = low if favors_leader else high
    else:
        threshold = None
        probe = low if favors_leader else high
        while (probe >= 0 if favors_leader else probe <= 1.0) and leader_still_first(probe):
            threshold = probe
            probe += -step if favors_leader else step

    weight_delta = abs(current_weight - threshold) if threshold is not None else 0.0
    percent_change = (weight_delta / current_weight * 100) if current_weight else float("inf")

    return {
        "criterion_index": criterion_index,
        "criterion_name": criterion_name,
        "leader": leader,
        "runner_up": runner_up,
        "leader_Q": float(leader_score),
        "runner_up_Q": float(runner_score),
        "current_weight": current_weight,
        "direction": direction,
        "threshold_weight": threshold,
        "absolute_change": weight_delta,
        "percent_change": percent_change,
        "interpretation": (
            f"Щоб {runner_up} обійшов {leader}, вагу «{criterion_name}» потрібно "
            f"{'зменшити' if favors_leader else 'збільшити'} приблизно на "
            f"{weight_delta:.4f} ({percent_change:.1f}% від поточної ваги)."
        ),
    }
