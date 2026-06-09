"""Отримання фінансових показників з Yahoo Finance та шкала Min-Max 0–7."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

AVAILABLE_CRITERIA: dict[str, dict] = {
    "A1": {
        "name": "Дохідність (Return)",
        "key": "52WeekChange",
        "invert": False,
    },
    "A2": {
        "name": "Дивідендна дохідність (Div Yield)",
        "key": "dividendYield",
        "invert": False,
    },
    "A3": {
        "name": "P/E (Price-to-Earnings)",
        "key": "trailingPE",
        "invert": True,
    },
    "A4": {
        "name": "Волатильність (Beta)",
        "key": "beta",
        "invert": True,
    },
    "A5": {
        "name": "Капіталізація (Market Cap)",
        "key": "marketCap",
        "invert": False,
    },
}


@dataclass
class StockDataResult:
    tickers: list[str]
    criteria_ids: list[str]
    criteria_names: list[str]
    raw_values: pd.DataFrame
    scaled_scores: pd.DataFrame
    quality_scores: pd.Series


def _safe_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        result = float(value)
        if np.isnan(result) or np.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def extract_raw_value(info: dict, criterion: dict) -> float:
    """Витягує сире значення критерію з yfinance .info."""
    key = criterion["key"]
    raw = _safe_float(info.get(key), 0.0)

    if criterion["invert"]:
        if raw == 0:
            return 0.0
        return 1.0 / raw
    return raw


def fetch_raw_data(tickers: list[str], criteria_ids: list[str]) -> pd.DataFrame:
    """Завантажує сирі значення критеріїв для кожного тікера."""
    rows = []
    for ticker in tickers:
        info = yf.Ticker(ticker).info
        row = {"Ticker": ticker}
        for cid in criteria_ids:
            criterion = AVAILABLE_CRITERIA[cid]
            row[cid] = extract_raw_value(info, criterion)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Ticker")


def min_max_scale_to_7(values: np.ndarray) -> np.ndarray:
    """Лінійне масштабування на діапазон [0, 7]."""
    x_min = values.min()
    x_max = values.max()
    if x_max == x_min:
        return np.full_like(values, 3.5, dtype=float)
    return (values - x_min) / (x_max - x_min) * 7.0


def scale_criteria(raw_df: pd.DataFrame, criteria_ids: list[str]) -> pd.DataFrame:
    """Min-Max 0–7 окремо для кожного критерію між обраними активами."""
    scaled = pd.DataFrame(index=raw_df.index)
    for cid in criteria_ids:
        scaled[cid] = min_max_scale_to_7(raw_df[cid].to_numpy(dtype=float))
    return scaled


def calculate_quality_scores(
    weights: np.ndarray,
    scaled_df: pd.DataFrame,
    criteria_ids: list[str],
) -> pd.Series:
    """Q_j = sum(a_i * x_ij)."""
    weight_map = dict(zip(criteria_ids, weights))
    quality = {}
    for ticker in scaled_df.index:
        q = sum(weight_map[cid] * scaled_df.loc[ticker, cid] for cid in criteria_ids)
        quality[ticker] = q
    return pd.Series(quality, name="Q")


def analyze_stocks(
    tickers: list[str],
    criteria_ids: list[str],
    weights: np.ndarray,
) -> StockDataResult:
    raw_values = fetch_raw_data(tickers, criteria_ids)
    scaled_scores = scale_criteria(raw_values, criteria_ids)
    quality_scores = calculate_quality_scores(weights, scaled_scores, criteria_ids)
    criteria_names = [AVAILABLE_CRITERIA[cid]["name"] for cid in criteria_ids]
    return StockDataResult(
        tickers=tickers,
        criteria_ids=criteria_ids,
        criteria_names=criteria_names,
        raw_values=raw_values,
        scaled_scores=scaled_scores,
        quality_scores=quality_scores,
    )
