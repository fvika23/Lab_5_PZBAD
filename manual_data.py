"""
Фіксовані дані з методички «Лабораторна робота 5 (2026)».
Табл. 2, 4, 6 та приклад сирих значень Yahoo Finance (розд. про yfinance).
"""

from __future__ import annotations

import pandas as pd

from yahoo_data import AVAILABLE_CRITERIA, StockDataResult, calculate_quality_scores

CRITERIA = ["A1", "A2", "A3", "A4", "A5"]
TICKERS = ["AAPL", "MSFT", "TSLA"]

# Верхній трикутник матриці парних порівнянь (табл. 2)
PAIRWISE_UPPER = [3, 5, 7, 9, 3, 5, 7, 3, 5, 3]

# Очікувані ваги з табл. 2 (для перевірки)
EXPECTED_WEIGHTS = [0.5100, 0.2638, 0.1296, 0.0636, 0.0329]
EXPECTED_CR = 0.054

# Сирі значення (приклад методички + табл. 6 для капіталізації)
RAW_VALUES: dict[str, dict[str, float]] = {
    "AAPL": {
        "A1": 0.123499274,       # 52WeekChange (~12.35%)
        "A2": 0.0042,           # dividendYield (~0.42%)
        "A3": 0.031896445,      # 1 / trailingPE
        "A4": 0.896057348,      # 1 / beta
        "A5": 3.644938780672e12,  # marketCap, табл. 6: 3.64 T
    },
    "MSFT": {
        "A1": 0.10,
        "A2": 0.0088,
        "A3": 0.0417008,
        "A4": 0.906618,
        "A5": 3.10e12,          # табл. 6: 3.10 T
    },
    "TSLA": {
        "A1": 0.254102,
        "A2": 0.0,
        "A3": 0.00279188,
        "A4": 0.556174,
        "A5": 0.80e12,          # табл. 6: 0.80 T (Xmin)
    },
}

# Min-Max 0-7 — табл. 4 методички
SCALED_SCORES: dict[str, dict[str, float]] = {
    "AAPL": {"A1": 7, "A2": 3, "A3": 5, "A4": 6, "A5": 7},
    "MSFT": {"A1": 6, "A2": 4, "A3": 5, "A4": 6, "A5": 7},
    "TSLA": {"A1": 5, "A2": 0, "A3": 2, "A4": 3, "A5": 6},
}

BASELINE_SCORES = {"A1": 6.0, "A2": 2.33, "A3": 4.0, "A4": 5.0, "A5": 6.67}

EXPECTED_QUALITY = {
    "AAPL": 5.6213,
    "MSFT": 5.3751,
    "TSLA": 3.1974,
}
EXPECTED_BASELINE_Q = 4.73

# Min-Max капіталізації — табл. 6
MARKET_CAP_SCALING = {
    "AAPL": {"X": 3.64e12, "score": 7.0},
    "MSFT": {"X": 3.10e12, "score": 5.67},
    "TSLA": {"X": 0.80e12, "score": 0.0},
}


def build_raw_dataframe(tickers: list[str], criteria_ids: list[str]) -> pd.DataFrame:
    rows = {cid: [RAW_VALUES[t][cid] for t in tickers] for cid in criteria_ids}
    return pd.DataFrame(rows, index=tickers)


def build_scaled_dataframe(tickers: list[str], criteria_ids: list[str]) -> pd.DataFrame:
    rows = {cid: [SCALED_SCORES[t][cid] for t in tickers] for cid in criteria_ids}
    return pd.DataFrame(rows, index=tickers)


def analyze_stocks_manual(
    tickers: list[str] | None = None,
    criteria_ids: list[str] | None = None,
    weights=None,
) -> StockDataResult:
    """Розрахунок Q на основі даних табл. 4 методички."""
    import numpy as np

    tickers = tickers or TICKERS
    criteria_ids = criteria_ids or CRITERIA
    weights_for_q = np.array(EXPECTED_WEIGHTS if criteria_ids == CRITERIA else weights)

    raw_values = build_raw_dataframe(tickers, criteria_ids)
    scaled_scores = build_scaled_dataframe(tickers, criteria_ids)
    quality_scores = calculate_quality_scores(weights_for_q, scaled_scores, criteria_ids)
    criteria_names = [AVAILABLE_CRITERIA[cid]["name"] for cid in criteria_ids]

    return StockDataResult(
        tickers=tickers,
        criteria_ids=criteria_ids,
        criteria_names=criteria_names,
        raw_values=raw_values,
        scaled_scores=scaled_scores,
        quality_scores=quality_scores,
    )
