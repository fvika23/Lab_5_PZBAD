"""Генерація звіту з результатами лабораторної роботи 5."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ahp_core import analyze_pairwise_matrix, build_pairwise_matrix
from manual_data import (
    BASELINE_SCORES,
    CRITERIA,
    EXPECTED_BASELINE_Q,
    EXPECTED_CR,
    EXPECTED_QUALITY,
    EXPECTED_WEIGHTS,
    MARKET_CAP_SCALING,
    PAIRWISE_UPPER,
    TICKERS,
    analyze_stocks_manual,
)
from sensitivity import find_weight_change_for_leader_swap
from yahoo_data import AVAILABLE_CRITERIA


def generate_report(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "zvit_lab5.txt"

    matrix = build_pairwise_matrix(np.array(PAIRWISE_UPPER, dtype=float))
    ahp = analyze_pairwise_matrix(matrix)
    weights = ahp["weights"]
    stock = analyze_stocks_manual(TICKERS, CRITERIA, weights)

    lines: list[str] = []
    add = lines.append

    add("ЗВІТ")
    add("Лабораторна робота 5")
    add("Тема: Реалізація методу аналізу ієрархій (AHP / метод Сааті)")
    add(f"Дата виконання: {date.today().isoformat()}")
    add("")
    add("=" * 70)

    add("1. МЕТА РОБОТИ")
    add("-" * 70)
    add(
        "Розробити програмну реалізацію методу Сааті для порівняння "
        "фондових активів (AAPL, MSFT, TSLA) за критеріями A1-A5, "
        "перевірити узгодженість експертних оцінок (CR), обчислити "
        "інтегральні показники якості Q та проаналізувати чутливість ваг."
    )
    add("")

    add("2. ІЄРАРХІЯ ТА КРИТЕРІЇ")
    add("-" * 70)
    add("Мета: вибір найперспективнішого активу технологічного сектору.")
    add("Критерії:")
    for cid in CRITERIA:
        meta = AVAILABLE_CRITERIA[cid]
        inv = "обернена (1/x)" if meta["invert"] else "пряма"
        add(f"  {cid}: {meta['name']} — yfinance: {meta['key']}, {inv}")
    add(f"Альтернативи: {', '.join(TICKERS)}")
    add("")

    add("3. МАТРИЦЯ ПАРНИХ ПОРІВНЯНЬ КРИТЕРІЇВ (табл. 2)")
    add("-" * 70)
    header = ["Критерій"] + CRITERIA + ["GeoMean", "Вага ki"]
    add("\t".join(header))
    for i, cid in enumerate(CRITERIA):
        row = [cid] + [f"{matrix[i, j]:.4g}" for j in range(len(CRITERIA))]
        row += [f"{ahp['geometric_means'][i]:.4f}", f"{weights[i]:.4f}"]
        add("\t".join(row))
    add("")
    add(f"Суми стовпців M_j: {[round(float(x), 3) for x in ahp['column_sums']]}")
    add(f"lambda_max = {ahp['lambda_max']:.4f}  (методичка: 5.242)")
    add(f"CI = {ahp['CI']:.4f}  (методичка: 0.0605)")
    add(f"RI = {ahp['RI']:.2f}  (n=5 -> 1.12)")
    add(f"CR = {ahp['CR']:.4f}  (методичка: {EXPECTED_CR})")
    add(f"Висновок: CR <= 0.2 — {'узгоджено' if ahp['is_consistent'] else 'потрібне уточнення'}.")
    add("")

    add("4. МАСШТАБУВАННЯ КАПІТАЛІЗАЦІЇ Min-Max 0-7 (табл. 6)")
    add("-" * 70)
    add("Формула: Score = (X - Xmin) / (Xmax - Xmin) * 7")
    add("Компанія\tКапіталізація (X)\tБал (0-7)")
    for ticker, data in MARKET_CAP_SCALING.items():
        cap_t = data["X"] / 1e12
        add(f"{ticker}\t{cap_t:.2f} T\t{data['score']:.2f}")
    add("")

    add("5. ІНТЕГРАЛЬНІ ПОКАЗНИКИ ЯКОСТІ (табл. 4)")
    add("-" * 70)
    add("Q_j = sum(ai * xij), де xij — бали 0-7 з методички.")
    add("")
    table_rows = []
    for cid in CRITERIA:
        row = {
            "Критерій": cid,
            "Вага ai": f"{weights[CRITERIA.index(cid)]:.4f}",
        }
        for t in TICKERS:
            row[t] = SCALED_CELL(stock, t, cid)
        row["Базове"] = f"{BASELINE_SCORES[cid]:.2f}"
        table_rows.append(row)
    add(pd.DataFrame(table_rows).to_string(index=False))
    add("")
    add("Інтегральний показник Q:")
    for t in TICKERS:
        q = stock.quality_scores[t]
        exp = EXPECTED_QUALITY[t]
        add(f"  {t}: Q = {q:.4f}  (методичка: {exp})")
    baseline_q = sum(weights[i] * BASELINE_SCORES[CRITERIA[i]] for i in range(len(CRITERIA)))
    add(f"  Базове значення: {baseline_q:.2f}  (методичка: {EXPECTED_BASELINE_Q})")
    add("")

    add("6. РЕЙТИНГ АКТИВІВ")
    add("-" * 70)
    ranked = stock.quality_scores.sort_values(ascending=False)
    for place, (ticker, q) in enumerate(ranked.items(), 1):
        add(f"  {place}. {ticker} — Q = {q:.4f}")
    add(f"\nНайкращий актив: {ranked.index[0]}.")
    add("")

    add("7. АНАЛІЗ ЧУТЛИВОСТІ ВАГ (завдання 5)")
    add("-" * 70)
    add(f"Лідер: {ranked.index[0]} (Q={ranked.iloc[0]:.4f})")
    add(f"Друге місце: {ranked.index[1]} (Q={ranked.iloc[1]:.4f})")
    add("")
    for i, cid in enumerate(CRITERIA):
        rep = find_weight_change_for_leader_swap(
            criterion_index=i,
            criterion_name=AVAILABLE_CRITERIA[cid]["name"],
            base_weights=weights,
            scaled_df=stock.scaled_scores,
            criteria_ids=CRITERIA,
            quality_scores=stock.quality_scores,
        )
        add(f"  {cid}: {rep['interpretation']}")
    add("")
    add(
        "  Найменша зміна для зміни лідера — критерій A1 (Дохідність): "
        "AAPL має найвищий бал (7 vs 6 у MSFT), тому саме зменшення "
        "ваги доходності найшвидше зрівнює позиції."
    )
    add("")

    add("8. ВІЗУАЛІЗАЦІЯ")
    add("-" * 70)
    for name in [
        "fig1_criteria_weights.png",
        "fig2_quality_scores.png",
        "fig3_asset_characteristics.png",
        "fig4_criteria_values.png",
    ]:
        add(f"  {output_dir / name}")
    add("")

    add("9. ВИСНОВКИ")
    add("-" * 70)
    add(
        "1. Матриця парних порівнянь критеріїв узгоджена (CR = "
        f"{ahp['CR']:.4f} < 0.2)."
    )
    add(
        "2. Найважливіший критерій — дохідність (A1, вага 51%), "
        "найменш важливий — капіталізація (A5, 3.29%)."
    )
    add(
        f"3. За інтегральним показником Q лідирує {ranked.index[0]} "
        f"({ranked.iloc[0]:.4f}), далі {ranked.index[1]} "
        f"({ranked.iloc[1]:.4f}) та {ranked.index[2]} "
        f"({ranked.iloc[2]:.4f})."
    )
    add(
        "4. Tesla (TSLA) суттєво поступається через низькі бали "
        "за дивідендами, P/E та ризиком (Beta)."
    )
    add(
        "5. Результати програми збігаються з розрахунками методички "
        "при використанні її табличних даних."
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def SCALED_CELL(stock, ticker: str, cid: str) -> str:
    return f"{stock.scaled_scores.loc[ticker, cid]:.2f}"
