"""PageRank ranking of European football clubs from heterogeneous match CSVs with automated dynamic network graph generation."""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import time

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
import requests
import seaborn as sns


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on Windows consoles (cp1252) for Macedonian text."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


_configure_stdio()

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger("pagerank")

# ---------------------------------------------------------------------------
# CLI Arguments & Configuration
# ---------------------------------------------------------------------------
def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PageRank анализа и динамична мрежна визуелизација")
    parser.add_argument("--scenario", type=int, default=None, help="Сценарио (1, 2 или 3)")
    parser.add_argument("--league", type=str, default=None, help="Филтер по лига (пр. 'La Liga', 'Premier League')")
    parser.add_argument("--top", type=int, default=15, help="Број на клубови во мрежниот граф")
    return parser.parse_args()


CLI_ARGS = parse_cli_args()

SCENARIO = CLI_ARGS.scenario if CLI_ARGS.scenario is not None else int(input("Изберете сценарио (1 - Хомогени, 2 - Хиерархиски, 3 - Линеарно опаѓање 5м): ").strip() or "3")
MIN_MATCHES = 10
PAGERANK_ALPHA = 0.85
DRAW_WEIGHT = 0.55
LOSS_BACK = 0.10
GOAL_BONUS = 0.05
DATA_DIR = "data"
CUPS_DIR = "cups"
RESULTS_DIR = "results"  # Фолдер за сите излезни резултати
DOWNLOAD_TIMEOUT_SEC = 8
MIN_CSV_BYTES = 80

COMPETITION_COEF: dict[str, float] = {
    "Premier League": 1.0,
    "La Liga": 1.0,
    "Serie A": 1.0,
    "Bundesliga": 1.0,
    "Ligue 1": 1.0,
    "Eredivisie": 0.8,
    "Championship": 0.6,
    "Scottish Premiership": 0.4,
    "National Cup": 0.9,
    "Champions League": 1.5,
    "Europa League": 1.3,
    "Conference League": 1.2,
    "FA Cup": 0.9,
    "Copa del Rey": 0.9,
    "DFB-Pokal": 0.9,
    "Coppa Italia": 0.9,
    "EFL Cup": 0.9,
    "UEFA Champions League": 1.5,
    "UEFA Europa League": 1.3,
    "UEFA Conference League": 1.2,
}

LEAGUE_CODES: dict[str, str] = {
    "e0": "Premier League",
    "e1": "Championship",
    "sp1": "La Liga",
    "i1": "Serie A",
    "d1": "Bundesliga",
    "f1": "Ligue 1",
    "n1": "Eredivisie",
    "sc0": "Scottish Premiership",
}

EUROPEAN_COMPS = frozenset(
    {"Champions League", "Europa League", "Conference League", "UEFA Champions League", "UEFA Europa League", "UEFA Conference League"}
)

TEAM_NAME_MAPPING: dict[str, str] = {
    "Paris SG": "PSG",
    "Paris Saint Germain": "PSG",
    "Paris Saint-Germain": "PSG",
    "Bayern München": "Bayern Munich",
    "Bayern Munchen": "Bayern Munich",
    "Manchester Utd": "Manchester United",
    "Man United": "Manchester United",
    "Man Utd": "Manchester United",
    "Man City": "Manchester City",
    "Ath Madrid": "Atletico Madrid",
    "Atl. Madrid": "Atletico Madrid",
    "Atlético Madrid": "Atletico Madrid",
    "Atletico Madrid": "Atletico Madrid",
    "Milan": "AC Milan",
    "Roma": "AS Roma",
    "Leverkusen": "Bayer Leverkusen",
    "Ein Frankfurt": "Eintracht Frankfurt",
    "Vallecano": "Rayo Vallecano",
    "Sociedad": "Real Sociedad",
    "PSV Eindhoven": "PSV",
}

COLUMN_MAPPING: dict[str, str] = {
    "Home": "HomeTeam",
    "Away": "AwayTeam",
    "homeTeam": "HomeTeam",
    "awayTeam": "HomeTeam",
    "home_team": "HomeTeam",
    "away_team": "AwayTeam",
    "Team1": "HomeTeam",
    "Team2": "AwayTeam",
    "Home_Team": "HomeTeam",
    "Away_Team": "AwayTeam",
    "HG": "FTHG",
    "AG": "FTAG",
    "homeScore": "FTHG",
    "awayScore": "FTAG",
    "ft_home": "FTHG",
    "ft_away": "FTAG",
    "HomeGoals": "FTHG",
    "AwayGoals": "FTAG",
    "matchDate": "Date",
    "date": "Date",
    "kickoff_utc": "Date",
    "league_name": "Comp",
}

REQUIRED_COLUMNS = frozenset({"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"})

FOOTBALL_DATA_URLS: dict[str, str] = {
    "E0": "https://football-data.co.uk/mmz4281/2627/E0.csv",
    "E1": "https://football-data.co.uk/mmz4281/2627/E1.csv",
    "SP1": "https://football-data.co.uk/mmz4281/2627/SP1.csv",
    "I1": "https://football-data.co.uk/mmz4281/2627/I1.csv",
    "D1": "https://football-data.co.uk/mmz4281/2627/D1.csv",
    "F1": "https://football-data.co.uk/mmz4281/2627/F1.csv",
    "N1": "https://football-data.co.uk/mmz4281/2627/N1.csv",
    "SC0": "https://football-data.co.uk/mmz4281/2627/SC0.csv",
}


# ---------------------------------------------------------------------------
# Downloads & Ingestion
# ---------------------------------------------------------------------------
def _looks_like_csv(content: bytes) -> bool:
    if len(content) < MIN_CSV_BYTES:
        return False
    head = content[:400].decode("utf-8", errors="replace").lstrip()
    if head.lower().startswith("<!doctype") or head.lower().startswith("<html"):
        return False
    first_line = head.splitlines()[0] if head.splitlines() else ""
    return "," in first_line


def download_latest_data() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    all_exist = True
    for code in FOOTBALL_DATA_URLS:
        dest = os.path.join(DATA_DIR, f"{code}_26-27.csv")
        if not os.path.exists(dest) or (time.time() - os.path.getmtime(dest)) / 3600 > 24:
            all_exist = False
            break

    if all_exist:
        print("Проверка на локалните фајлови: Ажурирани се (помлади од 24 часа).\n")
        return

    print("Проверка на серверите и ажурирање на дневните фајлови...")
    for code, url in FOOTBALL_DATA_URLS.items():
        dest = os.path.join(DATA_DIR, f"{code}_26-27.csv")
        try:
            response = requests.get(url, timeout=DOWNLOAD_TIMEOUT_SEC, headers={"User-Agent": "FINKI-Thesis/1.0"})
            if response.status_code == 200 and _looks_like_csv(response.content):
                with open(dest, "wb") as handle:
                    handle.write(response.content)
        except Exception:
            pass


def detect_competition(path: str) -> str | None:
    name = os.path.basename(path).lower()
    if "champions" in name:
        return "Champions League"
    if "europa" in name:
        return "Europa League"
    if "conference" in name:
        return "Conference League"
    if "cup" in name or "copa" in name or name.startswith("fa"):
        return "National Cup"
    for code, comp in LEAGUE_CODES.items():
        if name.startswith(code):
            return comp
    return None


def stage_multiplier(comp: str, match_date: pd.Timestamp) -> float:
    if SCENARIO == 1 or comp not in EUROPEAN_COMPS or pd.isna(match_date):
        return 1.0
    month, day = int(match_date.month), int(match_date.day)
    if month == 2 : return 1.1
    if month == 3: return 1.2
    if month == 4: return 1.4
    if month == 5: return 1.6 if day < 20 else 1.8
    if month == 6: return 1.8
    return 1.0


def time_weight_for(days: int) -> float:
    if SCENARIO == 3:
        max_days = 150
        if days > max_days:
            return 0.0
        return max(0.0, 1.0 - (days / max_days))
    return 1.0


def current_season_start(max_date: pd.Timestamp) -> pd.Timestamp:
    year = int(max_date.year) if int(max_date.month) >= 8 else int(max_date.year) - 1
    return pd.Timestamp(year=year, month=8, day=1)


def _read_csv_safely(path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Encoding error for {os.path.basename(path)}")


def _normalize_frame(df: pd.DataFrame, competition: str) -> tuple[pd.DataFrame, int]:
    df = df.rename(columns=COLUMN_MAPPING)
    if not REQUIRED_COLUMNS.issubset(df.columns):
        raise ValueError("Missing required columns")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce")
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip().replace(TEAM_NAME_MAPPING)
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip().replace(TEAM_NAME_MAPPING)
    df["Comp"] = competition
    df["LeagueWeight"] = COMPETITION_COEF.get(competition, 1.0)
    return df, 0


def load_data(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    cup_file = os.path.join(CUPS_DIR, "matches.csv")
    if os.path.exists(cup_file):
        files.append(cup_file)

    frames = []
    for path in files:
        basename = os.path.basename(path)
        competition = detect_competition(path)
        try:
            raw = _read_csv_safely(path)
            if basename == "matches.csv":
                ONLY_CUPS = frozenset({"FA Cup", "Copa del Rey", "DFB-Pokal", "Coppa Italia", "EFL Cup"})
                raw = raw.rename(columns=COLUMN_MAPPING)
                if "Comp" in raw.columns:
                    for comp_name, group_df in raw.groupby("Comp"):
                        comp_str = str(comp_name).strip()
                        if comp_str in ONLY_CUPS:
                            df_n, _ = _normalize_frame(group_df, comp_str)
                            if not df_n.empty: frames.append(df_n)
                continue
            if competition:
                df, _ = _normalize_frame(raw, competition)
                if not df.empty: frames.append(df)
        except Exception:
            pass

    master_df = pd.concat(frames, ignore_index=True)
    master_df["Date"] = pd.to_datetime(master_df["Date"], utc=True, errors="coerce").dt.tz_localize(None)
    return master_df.dropna(subset=["Date"])


# ---------------------------------------------------------------------------
# Graph Construction & PageRank Calculation
# ---------------------------------------------------------------------------
def add_edge(graph: nx.DiGraph, source: str, target: str, weight: float) -> None:
    if graph.has_edge(source, target):
        graph[source][target]["weight"] += weight
    else:
        graph.add_edge(source, target, weight=weight)


def build_graph(df: pd.DataFrame, max_date: pd.Timestamp) -> tuple[nx.DiGraph, dict[str, int]]:
    graph = nx.DiGraph()
    counts: dict[str, int] = {}
    for row in df.itertuples(index=False):
        home, away = row.HomeTeam, row.AwayTeam
        counts[home] = counts.get(home, 0) + 1
        counts[away] = counts.get(away, 0) + 1

        days_diff = (max_date - row.Date).days if pd.notna(row.Date) else 0
        recency = time_weight_for(int(days_diff))
        if SCENARIO == 3 and recency == 0.0:
            continue

        stage = stage_multiplier(row.Comp, row.Date)
        base = recency * float(row.LeagueWeight) * stage
        if base <= 0: continue

        home_goals, away_goals = int(row.FTHG), int(row.FTAG)
        if home_goals == away_goals:
            draw = DRAW_WEIGHT * base
            add_edge(graph, home, away, draw)
            add_edge(graph, away, home, draw)
            continue

        if home_goals > away_goals:
            winner, loser, goal_diff = home, away, home_goals - away_goals
        else:
            winner, loser, goal_diff = away, home, away_goals - home_goals

        win_weight = (1.0 + GOAL_BONUS * min(goal_diff, 3)) * base
        loss_weight = LOSS_BACK * win_weight

        # Насока: Од губитник кон победник (пренос на репутација)
        add_edge(graph, loser, winner, win_weight)
        add_edge(graph, winner, loser, loss_weight)

    return graph, counts


def compute_ranking(graph: nx.DiGraph, counts: dict[str, int], min_matches: int) -> list[tuple[str, float]]:
    scores = nx.pagerank(graph, weight="weight", alpha=PAGERANK_ALPHA)
    ranked = [(team, score) for team, score in scores.items() if counts.get(team, 0) >= min_matches]
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


# ---------------------------------------------------------------------------
# Fully Dynamic Network Graph Generation (No Hardcoded Teams)
# ---------------------------------------------------------------------------
def generate_dynamic_network_graph(
    graph: nx.DiGraph,
    ranked: list[tuple[str, float]],
    league_name: str = "Site_Ligi",
    top_n: int = 15,
) -> None:
    """Динамично креира мрежен граф за врвните тимови од реалните податоци и го зачувува во results."""
    if not ranked:
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pr_map = dict(ranked)
    top_teams = [team for team, _ in ranked[:top_n]]

    sub_g = graph.subgraph(top_teams).copy()
    if sub_g.number_of_nodes() == 0:
        return

    fig, ax = plt.subplots(figsize=(12, 8.5), facecolor="white")
    ax.set_facecolor("white")

    ordered_nodes = [t for t in top_teams if t in sub_g.nodes]
    angles = np.linspace(0, 2 * np.pi, len(ordered_nodes), endpoint=False) + np.pi / 8
    pos = {node: (np.cos(ang), np.sin(ang)) for node, ang in zip(ordered_nodes, angles)}

    max_pr = max(pr_map[n] for n in ordered_nodes)
    min_pr = min(pr_map[n] for n in ordered_nodes)
    node_sizes = [
        1800 + ((pr_map[n] - min_pr) / (max_pr - min_pr + 1e-9)) * 3800
        for n in ordered_nodes
    ]
    node_colors = [
        "#D9534F" if i < 3 else ("#2E7D32" if i < 7 else "#1B365D")
        for i in range(len(ordered_nodes))
    ]

    nx.draw_networkx_nodes(
        sub_g, pos, nodelist=ordered_nodes, node_size=node_sizes,
        node_color=node_colors, edgecolors="white", linewidths=2.2, ax=ax
    )

    edges_with_w = [
        (u, v, d["weight"])
        for u, v, d in sub_g.edges(data=True)
        if d.get("weight", 0) >= 0.40
    ]
    if edges_with_w:
        max_w = max(w for _, _, w in edges_with_w) if edges_with_w else 1.0
        rank_idx = {team: idx for idx, team in enumerate(ordered_nodes)}

        upset_edges = [(u, v, w) for u, v, w in edges_with_w if rank_idx.get(u, 99) < rank_idx.get(v, 99)]
        normal_edges = [(u, v, w) for u, v, w in edges_with_w if rank_idx.get(u, 99) >= rank_idx.get(v, 99)]

        if normal_edges:
            nx.draw_networkx_edges(
                sub_g, pos, edgelist=[(u, v) for u, v, _ in normal_edges],
                width=[1.0 + (w / (max_w + 1e-9)) * 2.0 for _, _, w in normal_edges],
                edge_color="#8C9BA5", alpha=0.6, arrows=True, arrowsize=15,
                arrowstyle="-|>", connectionstyle="arc3,rad=0.14", node_size=node_sizes, ax=ax
            )

        if upset_edges:
            nx.draw_networkx_edges(
                sub_g, pos, edgelist=[(u, v) for u, v, _ in upset_edges],
                width=[2.2 + (w / (max_w + 1e-9)) * 3.5 for _, _, w in upset_edges],
                edge_color="#D9534F", alpha=0.92, arrows=True, arrowsize=24,
                arrowstyle="-|>", connectionstyle="arc3,rad=0.18", node_size=node_sizes, ax=ax
            )

    for idx, node in enumerate(ordered_nodes):
        x, y = pos[node]
        pr_val = pr_map[node]
        ax.text(
            x * 1.25, y * 1.25, f"#{idx + 1} {node}\n(PR: {pr_val:.5f})",
            fontsize=9, fontweight="bold", color="#111111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F9", edgecolor="#CBD5E1", lw=1)
        )

    legend_handles = [
        mpatches.Patch(color="#D9534F", label="Топ 3 лидери според PageRank"),
        mpatches.Patch(color="#2E7D32", label="Ранг 4–7 (големина на јазол = PR скор)"),
        mpatches.Patch(color="#1B365D", label=f"Останати клубови до Топ {len(ordered_nodes)}"),
        plt.Line2D([0], [0], color="#D9534F", lw=3.8, label="Дебела стрелка: победа над повисоко рангиран тим (пренос на висок PR)"),
        plt.Line2D([0], [0], color="#8C9BA5", lw=1.6, label="Тенка стрелка: победа на фаворит / стандарден меч"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=True, fontsize=8.5)

    safe_league = league_name.replace(" ", "_")
    out_file = os.path.join(RESULTS_DIR, f"graf_mreza_{safe_league}_Scen{SCENARIO}.png")
    ax.set_xlim(-1.60, 1.60)
    ax.set_ylim(-1.45, 1.45)
    ax.set_title(
        f"Динамичен мрежен граф: {league_name} (Сценарио {SCENARIO})\n"
        "Стрелката секогаш води од поразениот тим кон победничкиот тим (реални податоци)",
        fontsize=11.5, fontweight="bold", color="#1B365D", pad=14
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[ИНФО] Динамичниот мрежен граф е зачуван како слика: {out_file}")


# ---------------------------------------------------------------------------
# CLI, Export, Charts
# ---------------------------------------------------------------------------
def prompt_horizon_choice() -> str:
    print("\n" + "=" * 50)
    print(" ИЗБЕРЕТЕ ВРЕМЕНСКИ ПЕРИОД ЗА PAGERANK МОДЕЛОТ:")
    print("=" * 50)
    print(" 1. Последни 3 месеци")
    print(" 2. Последни 6 месеци")
    print(" 3. Последни 12 месеци (Една година)")
    print(" 4. Само тековната сезона (од август)")
    print(" 5. Сите достапни податоци (Без филтер)")
    print("=" * 50)
    return input("Внесете број на опција (1-5): ").strip() or "5"


def apply_time_filter(master: pd.DataFrame, choice: str, max_date: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    if choice == "1":
        return master[master["Date"] >= max_date - pd.DateOffset(months=3)], "Последни 3 месеци"
    if choice == "2":
        return master[master["Date"] >= max_date - pd.DateOffset(months=6)], "Последни 6 месеци"
    if choice == "3":
        return master[master["Date"] >= max_date - pd.DateOffset(months=12)], "Последни 12 месеци"
    if choice == "4":
        cutoff = current_season_start(max_date)
        return master[master["Date"] >= cutoff], f"Тековна сезона (од {cutoff.strftime('%d.%m.%Y')})"
    return master, "Без временски филтер (Сите податоци)"


def export_results(ranked: list[tuple[str, float]], counts: dict[str, int]) -> pd.DataFrame:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = pd.DataFrame(ranked, columns=["Team", "PageRank_Score"])
    results["Matches_Played"] = results["Team"].map(counts)
    results["PageRank_Score"] = results["PageRank_Score"].round(5)

    excel_filename = os.path.join(RESULTS_DIR, f"PageRank_Rezultati_Scenarioto_{SCENARIO}.xlsx")
    results.to_excel(excel_filename, index=False, sheet_name="PageRank Top List")
    print(f"\n[ИНФО] Резултатите се зачувани во Excel: {excel_filename}")
    return results


def save_top15_chart(results: pd.DataFrame) -> None:
    if results.empty:
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    top_15 = results.head(15)
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    sns.barplot(x="PageRank_Score", y="Team", data=top_15, hue="Team", palette="Blues_r", legend=False)
    plt.title(f"Top 15 Football Teams - PageRank Model (Scenario {SCENARIO})", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("PageRank Score", fontsize=12)
    plt.ylabel("Team", fontsize=12)
    plt.tight_layout()

    graph_filename = os.path.abspath(os.path.join(RESULTS_DIR, f"PageRank_Top15_Scenarioto_{SCENARIO}.png"))
    plt.savefig(graph_filename, dpi=300)
    plt.close()
    print(f"[ИНФО] Бар-чарт графот е зачуван како слика: {graph_filename}")


def main() -> None:
    download_latest_data()
    master = load_data(os.path.join(DATA_DIR, "*.csv"))

    if CLI_ARGS.league:
        master = master[master["Comp"].str.lower() == CLI_ARGS.league.lower()]
        print(f"[ФИЛТЕР ПО ЛИГА] Вчитани се само натпревари од: {CLI_ARGS.league} ({len(master)} меча)")

    if master.empty or "Date" not in master.columns:
        print("Нема доволно податоци.")
        sys.exit(1)

    max_date = pd.Timestamp(master["Date"].max())

    if SCENARIO == 3:
        cutoff = max_date - pd.DateOffset(days=150)
        filtered = master[master["Date"] >= cutoff]
        label = "Сценарио 3: Фиксно последни 150 дена (Линеарно опаѓање)"
    else:
        choice = prompt_horizon_choice()
        filtered, label = apply_time_filter(master, choice, max_date)

    print(f"\n[ИЗБРАНО] {label}")
    print(f"Вкупен број на натпревари по филтрирањето: {len(filtered)}")
    print(f"ПОСЛЕДЕН ДАТУМ ВО АНАЛИЗАТА: {max_date.strftime('%d.%m.%Y')} (Сценарио {SCENARIO})")
    print("=" * 50)

    if filtered.empty:
        print("Нема натпревари во избраниот период.")
        sys.exit(1)

    graph, counts = build_graph(filtered, max_date)
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        print("Графот е празен.")
        sys.exit(1)

    ranked = compute_ranking(graph, counts, MIN_MATCHES)
    if not ranked:
        print(f"Нема клубови со најмалку {MIN_MATCHES} натпревари.")
        sys.exit(1)

    print("\n" + "=" * 50)
    print(f"--- РАНГ ЛИСТА (Сценарио {SCENARIO}), мин. {MIN_MATCHES} натпревари ---")
    print("=" * 50)
    for index, (team, score) in enumerate(ranked[:25], 1):
        print(f"{index:2d}. {team:<22}: {score:.5f}  (натпревари: {counts[team]})")

    results = export_results(ranked, counts)
    save_top15_chart(results)

    # ДИНАМИЧНО ГЕНЕРИРАЊЕ НА МРЕЖНИОТ ГРАФ СО РЕАЛНИ ПОДАТОЦИ
    generate_dynamic_network_graph(graph, ranked, league_name=CLI_ARGS.league or "Site_Ligi", top_n=CLI_ARGS.top)


if __name__ == "__main__":
    main()