import argparse
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from matplotlib import pyplot as plt

from main import SCENARIO


def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PageRank анализа и мрежна визуелизација")
    parser.add_argument("--scenario", type=int, default=None, help="Сценарио (1, 2 или 3)")
    parser.add_argument("--period", type=str, default=None, help="Период (1-5)")
    parser.add_argument("--league", type=str, default=None, help="Филтер по лига (пр. 'La Liga', 'Premier League')")
    parser.add_argument("--top", type=int, default=12, help="Број на клубови во мрежниот граф")
    return parser.parse_args()


def generate_dynamic_network_graph(
    graph: nx.DiGraph,
    ranked: list[tuple[str, float]],
    league_name: str = "Сите лиги",
    top_n: int = 12,
) -> None:
    """Динамично го исцртува реалниот насочен тежински граф без хардкодирани тимови или ребра."""
    if not ranked:
        return

    pr_map = dict(ranked)
    top_teams = [team for team, _ in ranked[:top_n]]

    # Издвој го подграфот само за Топ N тимови од избраната лига/анализа
    sub_g = graph.subgraph(top_teams).copy()
    if sub_g.number_of_nodes() == 0:
        print("[ПРЕДУПРЕДУВАЊЕ] Нема доволно јазли за мрежниот граф.")
        return

    fig, ax = plt.subplots(figsize=(12, 8.5), facecolor="white")
    ax.set_facecolor("white")

    # Кружен распоред на реалните тимови подредени по PageRank
    ordered_nodes = [t for t in top_teams if t in sub_g.nodes]
    angles = np.linspace(0, 2 * np.pi, len(ordered_nodes), endpoint=False) + np.pi / 8
    pos = {node: (np.cos(ang), np.sin(ang)) for node, ang in zip(ordered_nodes, angles)}

    max_pr = max(pr_map[n] for n in ordered_nodes)
    min_pr = min(pr_map[n] for n in ordered_nodes)
    node_sizes = [
        1800 + ((pr_map[n] - min_pr) / (max_pr - min_pr + 1e-9)) * 3600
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

    # Прикажи ги најсилните ребра (победи) за да остане графот чист и читлив
    edges_with_w = [
        (u, v, d["weight"])
        for u, v, d in sub_g.edges(data=True)
        if d.get("weight", 0) >= 0.45
    ]
    if edges_with_w:
        max_w = max(w for _, _, w in edges_with_w)
        # Изненадувања (upsets): послабо рангиран тим (губитник -> победник) победил посилен тим
        rank_idx = {team: idx for idx, team in enumerate(ordered_nodes)}
        upset_edges = [(u, v, w) for u, v, w in edges_with_w if rank_idx[u] < rank_idx[v]]
        normal_edges = [(u, v, w) for u, v, w in edges_with_w if rank_idx[u] >= rank_idx[v]]

        if normal_edges:
            nx.draw_networkx_edges(
                sub_g, pos, edgelist=[(u, v) for u, v, _ in normal_edges],
                width=[1.0 + (w / max_w) * 2.5 for _, _, w in normal_edges],
                edge_color="#8C9BA5", alpha=0.65, arrows=True, arrowsize=16,
                arrowstyle="-|>", connectionstyle="arc3,rad=0.14", node_size=node_sizes, ax=ax
            )

        if upset_edges:
            nx.draw_networkx_edges(
                sub_g, pos, edgelist=[(u, v) for u, v, _ in upset_edges],
                width=[2.2 + (w / max_w) * 3.8 for _, _, w in upset_edges],
                edge_color="#D9534F", alpha=0.92, arrows=True, arrowsize=24,
                arrowstyle="-|>", connectionstyle="arc3,rad=0.18", node_size=node_sizes, ax=ax
            )

    # Радијални натписи надвор од круговите со реалниот PageRank скор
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
    out_file = f"graf_mreza_{safe_league}_Scen{SCENARIO}.png"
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
    print(f"[ИНФО] Динамичниот мрежен граф е зачуван како: {out_file}")