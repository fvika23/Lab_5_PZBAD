"""
Повний запуск лабораторної роботи 5 на даних методички.
Запуск: python run_lab.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ahp_core import analyze_pairwise_matrix, build_pairwise_matrix
from main import print_pairwise_report, print_stock_report, run_sensitivity
from manual_data import (
    CRITERIA,
    EXPECTED_CR,
    EXPECTED_QUALITY,
    EXPECTED_WEIGHTS,
    PAIRWISE_UPPER,
    TICKERS,
    analyze_stocks_manual,
)
from report import generate_report
from visualization import generate_all_charts
from yahoo_data import AVAILABLE_CRITERIA


def verify_results(ahp_result: dict, stock_result) -> None:
    weights = ahp_result["weights"]
    for i, expected in enumerate(EXPECTED_WEIGHTS):
        diff = abs(weights[i] - expected)
        assert diff < 0.001, f"Вага {CRITERIA[i]}: {weights[i]} != {expected}"

    assert abs(ahp_result["CR"] - EXPECTED_CR) < 0.01, f"CR={ahp_result['CR']}"

    for ticker, expected_q in EXPECTED_QUALITY.items():
        actual = stock_result.quality_scores[ticker]
        assert abs(actual - expected_q) < 0.001, f"Q({ticker})={actual} != {expected_q}"

    print("\n[OK] Розрахунки збігаються з методичкою (ваги, CR, Q).")


def export_tables(stock_result, weights: np.ndarray, output_dir: Path) -> None:
    rows = []
    for i, cid in enumerate(stock_result.criteria_ids):
        row = {"Критерій": cid, "Вага": f"{weights[i]:.4f}"}
        for ticker in stock_result.tickers:
            row[ticker] = stock_result.scaled_scores.loc[ticker, cid]
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "table4_scores.csv", index=False, encoding="utf-8-sig")
    stock_result.raw_values.to_csv(output_dir / "raw_values.csv", encoding="utf-8-sig")
    stock_result.quality_scores.to_csv(output_dir / "quality_scores.csv", encoding="utf-8-sig", header=["Q"])


def main() -> None:
    output_dir = Path(__file__).parent / "output"

    matrix = build_pairwise_matrix(np.array(PAIRWISE_UPPER, dtype=float))
    ahp_result = analyze_pairwise_matrix(matrix)
    weights = ahp_result["weights"]

    print("Лабораторна робота 5 — дані з методички")
    print_pairwise_report(CRITERIA, ahp_result)

    stock_result = analyze_stocks_manual(TICKERS, CRITERIA, weights)
    print_stock_report(stock_result, weights)
    verify_results(ahp_result, stock_result)

    labels = [f"{cid}\n{AVAILABLE_CRITERIA[cid]['name'][:12]}" for cid in CRITERIA]
    charts = generate_all_charts(labels, weights, stock_result.scaled_scores, stock_result.quality_scores, output_dir)
    export_tables(stock_result, weights, output_dir)

    print("\n" + "=" * 60)
    print("Візуалізація")
    print("=" * 60)
    for path in charts:
        print(f"  {path}")

    run_sensitivity(CRITERIA, weights, stock_result)

    report_path = generate_report(output_dir)
    print("\n" + "=" * 60)
    print("ЗВІТ ЗБЕРЕЖЕНО")
    print("=" * 60)
    print(f"  {report_path}")
    print(f"  CSV-таблиці у {output_dir}")
    print("\nЛабораторна робота 5 ГОТОВА.")


if __name__ == "__main__":
    main()
