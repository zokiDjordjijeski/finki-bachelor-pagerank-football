"""Automated EPL Match Predictions and Goal Difference Analysis using epl-2026-GMTStandardTime.csv."""

from __future__ import annotations

import os
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy.stats import poisson


def run_epl_predictions() -> None:
  # 1. Вчитување на специјализираните PageRank резултати за Премиер Лига
  pr_path = os.path.join(
      "results", "PageRank_Premier_Liga_Rezultati_Scenarioto_1.xlsx"
  )
  if not os.path.exists(pr_path):
    pr_path = "PageRank_Premier_Liga_Rezultati_Scenarioto_1.xlsx"

  df_pr = pd.read_excel(pr_path)
  team_col = (
      "Team"
      if "Team" in df_pr.columns
      else ("Тим" if "Тим" in df_pr.columns else df_pr.columns[0])
  )
  score_col = (
      "PageRank_Score" if "PageRank_Score" in df_pr.columns else df_pr.columns[1]
  )

  pr_map = {
      str(row[team_col]).strip(): float(row[score_col])
      for _, row in df_pr.iterrows()
  }

  name_map = {
      "Manchester United": "Manchester United",
      "Man Utd": "Manchester United",
      "Manchester City": "Manchester City",
      "Man City": "Manchester City",
      "Tottenham Hotspur": "Tottenham",
      "Tottenham": "Tottenham",
      "Newcastle United": "Newcastle",
      "Newcastle": "Newcastle",
      "Nottingham Forest": "Nottingham Forest",
      "Nott'm Forest": "Nottingham Forest",
      "Wolverhampton Wanderers": "Wolverhampton",
      "Wolves": "Wolverhampton",
      "West Ham United": "West Ham",
      "West Ham": "West Ham",
      "Brighton & Hove Albion": "Brighton",
      "Brighton": "Brighton",
  }

  def resolve_pr(team_name: str) -> float:
    clean = name_map.get(team_name, team_name)
    if clean in pr_map:
      return pr_map[clean]
    if team_name in pr_map:
      return pr_map[team_name]
    return np.median(list(pr_map.values())) if pr_map else 0.01

  # 2. Вчитување на epl-2026-GMTStandardTime.csv
  csv_file = os.path.join(
      "future_predictions", "epl-2026-GMTStandardTime.csv"
  )
  if not os.path.exists(csv_file):
    csv_file = "epl-2026-GMTStandardTime.csv"
  if not os.path.exists(csv_file):
    print(f"[ГРЕШКА] Фајлот epl-2026-GMTStandardTime.csv не е пронајден.")
    return

  df_fix = pd.read_csv(csv_file)
  print(f"[ИНФО] Вчитани се {len(df_fix)} натпревари од {csv_file}")

  beta, home_adv, draw_c = 1.4055, 0.2923, -0.1307

  predictions = []
  for _, row in df_fix.iterrows():
    match_no = row.get("Match Number", "")
    round_no = row.get("Round Number", "")
    date_val = str(row.get("Date", "")).strip()
    location = str(row.get("Location", "")).strip()
    h = str(row.get("Home Team", "")).strip()
    a = str(row.get("Away Team", "")).strip()
    actual_res = (
        str(row.get("Result", "")).strip()
        if pd.notna(row.get("Result"))
        else ""
    )

    if not h or not a or h == "nan" or a == "nan":
      continue

    pr_h = resolve_pr(h)
    pr_a = resolve_pr(a)

    # Веројатности (Logistic Logit)
    x_val = np.log(pr_h / pr_a)
    s_h = beta * x_val + home_adv
    s_d = draw_c - 0.25 * abs(s_h)
    exps = np.exp([s_h, s_d, 0.0])
    p1, px, p2 = exps / np.sum(exps)

    # Poisson xG & Гол-разлика
    lam_h = 1.45 * ((pr_h / pr_a) ** 0.55) * 1.12
    lam_a = 1.45 * ((pr_a / pr_h) ** 0.55)
    goal_diff = lam_h - lam_a

    best_score = (0, 0)
    best_score_prob = -1.0
    for gh in range(6):
      for ga in range(6):
        sp = poisson.pmf(gh, lam_h) * poisson.pmf(ga, lam_a)
        if sp > best_score_prob:
          best_score_prob = sp
          best_score = (gh, ga)

    prob_choices = [("1", p1), ("X", px), ("2", p2)]
    most_likely_tip, max_prob = max(prob_choices, key=lambda x: x[1])

    hit_status = "Претстои"
    if actual_res and "-" in actual_res:
      parts = actual_res.split("-")
      hg, ag = int(parts[0].strip()), int(parts[1].strip())
      actual_outcome = "1" if hg > ag else ("X" if hg == ag else "2")
      hit_status = (
          "ТОЧНО" if actual_outcome == most_likely_tip else "ПРОМАШЕНО"
      )

    predictions.append({
        "Коло": round_no,
        "Меч №": match_no,
        "Датум": date_val,
        "Стадион": location,
        "Домаќин": h,
        "Гостин": a,
        "PR_Домаќин": round(pr_h, 5),
        "PR_Гостин": round(pr_a, 5),
        "Вер_1": round(p1, 4),
        "Вер_X": round(px, 4),
        "Вер_2": round(p2, 4),
        "xG_Домаќин": round(lam_h, 2),
        "xG_Гостин": round(lam_a, 2),
        "Гол_Разлика": round(goal_diff, 2),
        "Точен_Резултат": f"{best_score[0]}:{best_score[1]}",
        "Прогноза": most_likely_tip,
        "Сигурност": round(max_prob, 4),
        "Реален_Резултат": actual_res if actual_res else "Претстои",
        "Статус": hit_status,
    })

  df_out = pd.DataFrame(predictions)
  played = df_out[df_out["Статус"] != "Претстои"]
  accuracy = (
      (played["Статус"] == "ТОЧНО").mean() * 100 if len(played) > 0 else 0
  )

  # 3. Зачувување во чист професионален извештај во results фолдерот
  os.makedirs("results", exist_ok=True)
  out_excel = os.path.join("results", "Predviduvanja_EPL_Specijaliziran.xlsx")

  wb = openpyxl.Workbook()
  ws = wb.active
  ws.title = "ЕПЛ_Специјализирани_Прогнози"
  ws.views.sheetView[0].showGridLines = True

  NAVY_HEADER = PatternFill(
      start_color="1B365D", end_color="1B365D", fill_type="solid"
  )
  ZEBRA_FILL = PatternFill(
      start_color="F7FAFC", end_color="F7FAFC", fill_type="solid"
  )
  GREEN_FILL = PatternFill(
      start_color="E6F4EA", end_color="E6F4EA", fill_type="solid"
  )
  RED_FILL = PatternFill(
      start_color="FCE8E6", end_color="FCE8E6", fill_type="solid"
  )

  FONT_HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
  FONT_TITLE = Font(name="Calibri", size=14, bold=True, color="1B365D")
  FONT_REGULAR = Font(name="Calibri", size=11, color="1A202C")
  FONT_GREEN = Font(name="Calibri", size=11, bold=True, color="137333")
  FONT_RED = Font(name="Calibri", size=11, bold=True, color="C5221F")

  THIN_BORDER = Border(
      left=Side(style="thin", color="CBD5E0"),
      right=Side(style="thin", color="CBD5E0"),
      top=Side(style="thin", color="CBD5E0"),
      bottom=Side(style="thin", color="CBD5E0"),
  )

  ws["A1"] = (
      "СПЕЦИЈАЛИЗИРАНИ ПРЕДВИДУВАЊА ЗА ПРЕМИЕР ЛИГА (PageRank_Premier_Liga)"
  )
  ws["A1"].font = FONT_TITLE
  ws["A2"] = (
      f"Базирано директно врз специјализираната ЕПЛ ранг-листа (20 тима) |"
      f" Точност на досега одиграните {len(played)} меча: {accuracy:.1f}% |"
      f" Претстојни мечеви: {len(df_out) - len(played)}"
  )
  ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="4A5568")

  headers = [
      "Коло",
      "Меч №",
      "Датум",
      "Стадион",
      "Домаќин",
      "Гостин",
      "PR Дом.",
      "PR Гост.",
      "Вер. 1",
      "Вер. X",
      "Вер. 2",
      "xG Дом.",
      "xG Гост.",
      "Гол-Разлика",
      "Точен Рез.",
      "Прогноза",
      "Сигурност",
      "Реален Рез.",
      "Статус",
  ]

  for c_idx, h in enumerate(headers, 1):
    cell = ws.cell(4, c_idx, h)
    cell.font = FONT_HEADER
    cell.fill = NAVY_HEADER
    cell.alignment = Alignment(
        horizontal="center", vertical="center", wrap_text=True
    )
    cell.border = THIN_BORDER
  ws.row_dimensions[4].height = 30

  for idx, r in df_out.iterrows():
    rn = 5 + idx
    vals = [
        r["Коло"],
        r["Меч №"],
        r["Датум"],
        r["Стадион"],
        r["Домаќин"],
        r["Гостин"],
        r["PR_Домаќин"],
        r["PR_Гостин"],
        r["Вер_1"],
        r["Вер_X"],
        r["Вер_2"],
        r["xG_Домаќин"],
        r["xG_Гостин"],
        r["Гол_Разлика"],
        r["Точен_Резултат"],
        r["Прогноза"],
        r["Сигурност"],
        r["Реален_Резултат"],
        r["Статус"],
    ]
    for c_idx, val in enumerate(vals, 1):
      cell = ws.cell(rn, c_idx, val)
      cell.font = FONT_REGULAR
      cell.border = THIN_BORDER
      if idx % 2 == 1:
        cell.fill = ZEBRA_FILL
      if c_idx in (7, 8):
        cell.number_format = "0.00000"
      elif c_idx in (9, 10, 11, 17):
        cell.number_format = "0.0%"
      elif c_idx in (12, 13, 14):
        cell.number_format = "0.00"
      if c_idx in (1, 2, 3, 15, 16, 18, 19):
        cell.alignment = Alignment(horizontal="center")
      if c_idx == 19:
        if val == "ТОЧНО":
          cell.fill = GREEN_FILL
          cell.font = FONT_GREEN
        elif val == "ПРОМАШЕНО":
          cell.fill = RED_FILL
          cell.font = FONT_RED

  for col in ws.columns:
    max_len = 0
    col_letter = get_column_letter(col[0].column)
    for cell in col:
      if cell.row in (1, 2):
        continue
      v = str(cell.value or "")
      max_len = max(max_len, len(v))
    ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 24)

  wb.save(out_excel)
  print(f"[ИНФО] Успешно генерирано во: {out_excel}")


if __name__ == "__main__":
  run_epl_predictions()