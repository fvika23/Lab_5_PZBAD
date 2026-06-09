"""
Лабораторна робота 5 — Метод аналізу ієрархій (AHP / Сааті)
Аналіз фондових активів на основі даних Yahoo Finance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ahp_core import analyze_pairwise_matrix, build_pairwise_matrix, upper_triangle_size
from sensitivity import find_weight_change_for_leader_swap
from visualization import generate_all_charts
from manual_data import BASELINE_SCORES, analyze_stocks_manual
from yahoo_data import AVAILABLE_CRITERIA, analyze_stocks

DEFAULT_TICKERS = ["AAPL", "MSFT", "TSLA"]

# Верхній трикутник матриці з табл. 2 методички (5 критеріїв A1–A5)
DEFAULT_PAIRWISE_5 = [3, 5, 7, 9, 3, 5, 7, 3, 5, 3]


def print_header(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def list_criteria() -> None:
    print("\nДоступні критерії:")
    for cid, meta in AVAILABLE_CRITERIA.items():
        inv = "обернена" if meta["invert"] else "пряма"
        print(f"  {cid}: {meta['name']} [{meta['key']}, {inv}]")


def select_criteria() -> list[str]:
    list_criteria()
    while True:
        raw = input(
            "\nОберіть 3–9 критеріїв через кому (напр. A1,A2,A3,A4,A5)\n"
            "Enter — стандартний набір A1–A5: "
        ).strip()
        if not raw:
            return ["A1", "A2", "A3", "A4", "A5"]
        ids = [x.strip().upper() for x in raw.split(",") if x.strip()]
        if len(ids) < 3 or len(ids) > 9:
            print("Потрібно від 3 до 9 критеріїв.")
            continue
        if any(cid not in AVAILABLE_CRITERIA for cid in ids):
            print("Невідомий критерій. Використовуйте A1–A5.")
            continue
        if len(set(ids)) != len(ids):
            print("Критерії не повинні повторюватися.")
            continue
        return ids


def select_tickers() -> list[str]:
    raw = input(
        f"\nВведіть тікери через кому (мін. 3, Enter — {', '.join(DEFAULT_TICKERS)}): "
    ).strip()
    if not raw:
        return DEFAULT_TICKERS.copy()
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    if len(tickers) < 3:
        print("Потрібно щонайменше 3 тікери.")
        return select_tickers()
    return tickers


def input_pairwise_values(n: int) -> list[float]:
    size = upper_triangle_size(n)
    print(f"\nМатриця парних порівнянь ({n}×{n}).")
    print("Шкала Сааті: 1, 2, 3, 4, 5, 6, 7, 8, 9 (або дроби 1/3, 1/5 …)")
    print(f"Потрібно {size} значень для верхнього трикутника (i < j).")

    use_default = input("Enter — використати приклад з методички (для 5 критеріїв): ").strip()
    if not use_default and n == 5:
        return DEFAULT_PAIRWISE_5.copy()

    values = []
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            while True:
                raw = input(f"  a[{i+1},{j+1}] (рядок {i+1}, стовпець {j+1}): ").strip()
                try:
                    val = eval(raw) if "/" in raw else float(raw)
                    if val <= 0:
                        raise ValueError
                    values.append(float(val))
                    idx += 1
                    break
                except Exception:
                    print("    Некоректне значення. Спробуйте знову.")
    return values


def print_pairwise_report(criteria_ids: list[str], result: dict) -> None:
    names = [AVAILABLE_CRITERIA[c]["name"] for c in criteria_ids]
    matrix = result["matrix"]
    geo = result["geometric_means"]
    weights = result["weights"]

    print_header("Матриця парних порівнянь критеріїв")
    header = ["Критерій"] + criteria_ids + ["GeoMean", "Вага"]
    print("\t".join(header))
    for i, cid in enumerate(criteria_ids):
        row = [cid] + [f"{matrix[i, j]:.4g}" for j in range(len(criteria_ids))]
        row += [f"{geo[i]:.4f}", f"{weights[i]:.4f}"]
        print("\t".join(row))

    print(f"\nСума ваг: {weights.sum():.4f}")
    print(f"Суми стовпців M_j: {result['column_sums']}")
    print(f"lambda_max = {result['lambda_max']:.4f}")
    print(f"CI = {result['CI']:.4f}")
    print(f"RI = {result['RI']:.2f}")
    print(f"CR = {result['CR']:.4f}")
    status = "ПРИЙНЯТНО (CR <= 0.2)" if result["is_consistent"] else "ПОТРІБНЕ УТОЧНЕННЯ (CR > 0.2)"
    print(f"Перевірка несуперечливості: {status}")


def print_stock_report(stock_result, weights: np.ndarray) -> None:
    print_header("Інтегральні показники якості (табл. 4)")

    criteria_ids = stock_result.criteria_ids
    raw = stock_result.raw_values
    scaled = stock_result.scaled_scores
    quality = stock_result.quality_scores

    rows = []
    for cid in criteria_ids:
        w_idx = criteria_ids.index(cid)
        row = {
            "Критерій": cid,
            "Назва": AVAILABLE_CRITERIA[cid]["name"],
            "Вага": f"{weights[w_idx]:.4f}",
        }
        for ticker in stock_result.tickers:
            row[f"{ticker} (0-7)"] = f"{scaled.loc[ticker, cid]:.2f}"
            row[f"{ticker} (raw)"] = f"{raw.loc[ticker, cid]:.6g}"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nІнтегральний показник Q:")
    for ticker, q in quality.sort_values(ascending=False).items():
        print(f"  {ticker}: {q:.4f}")

    baseline = scaled.mean(axis=0)
    if set(criteria_ids) == set(BASELINE_SCORES.keys()) and len(criteria_ids) == 5:
        baseline_q = sum(
            weights[i] * BASELINE_SCORES[criteria_ids[i]] for i in range(len(criteria_ids))
        )
        print(f"\nБазове значення (методичка, табл. 4): {baseline_q:.2f}")
    else:
        baseline_q = sum(weights[i] * baseline[criteria_ids[i]] for i in range(len(criteria_ids)))
        print(f"\nБазове значення (середнє по активах): {baseline_q:.2f}")


def run_sensitivity(
    criteria_ids: list[str],
    weights: np.ndarray,
    stock_result,
) -> None:
    print_header("Аналіз чутливості ваг критеріїв")
    ranked = stock_result.quality_scores.sort_values(ascending=False)
    print(f"Поточний лідер: {ranked.index[0]} (Q={ranked.iloc[0]:.4f})")
    print(f"Друге місце: {ranked.index[1]} (Q={ranked.iloc[1]:.4f})\n")

    for i, cid in enumerate(criteria_ids):
        report = find_weight_change_for_leader_swap(
            criterion_index=i,
            criterion_name=AVAILABLE_CRITERIA[cid]["name"],
            base_weights=weights,
            scaled_df=stock_result.scaled_scores,
            criteria_ids=criteria_ids,
            quality_scores=stock_result.quality_scores,
        )
        print(report["interpretation"])


def main() -> None:
    print_header("Лабораторна робота 5 — AHP (метод Сааті)")

    criteria_ids = select_criteria()
    tickers = select_tickers()
    n = len(criteria_ids)

    pairwise_values = input_pairwise_values(n)
    matrix = build_pairwise_matrix(np.array(pairwise_values, dtype=float), n=n)
    ahp_result = analyze_pairwise_matrix(matrix)
    weights = ahp_result["weights"]

    print_pairwise_report(criteria_ids, ahp_result)

    print("\nДані: методичка (Enter) або Yahoo Finance (y)? [Enter]: ", end="")
    data_source = input().strip().lower()

    if data_source == "y":
        print("Завантаження даних з Yahoo Finance…")
        stock_result = analyze_stocks(tickers, criteria_ids, weights)
    else:
        print("Використовуються дані з методички (табл. 4)…")
        stock_result = analyze_stocks_manual(tickers, criteria_ids, weights)
    print_stock_report(stock_result, weights)

    output_dir = Path(__file__).parent / "output"
    criteria_labels = [f"{cid}\n{AVAILABLE_CRITERIA[cid]['name'][:15]}" for cid in criteria_ids]
    charts = generate_all_charts(
        criteria_labels,
        weights,
        stock_result.scaled_scores,
        stock_result.quality_scores,
        output_dir,
    )
    print_header("Візуалізація")
    for path in charts:
        print(f"  Збережено: {path}")

    run_sensitivity(criteria_ids, weights, stock_result)

    print_header("Готово")
    print("Діаграми у папці output/. Підготуйте звіт з результатами.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nПерервано користувачем.")
        sys.exit(0)
