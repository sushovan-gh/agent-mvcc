"""Generate publication-quality vector PDF and high-DPI PNG figures for AgentMVCC.

Reads benchmarks/results/benchmark_summary.json and writes:
  1. paper/figures/fig1_safety_anomalies.{pdf,png}
  2. paper/figures/fig2_throughput_scaling.{pdf,png}
  3. paper/figures/fig3_token_waste.{pdf,png}
  4. paper/figures/fig4_tier_breakdown_ablation.{pdf,png}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# Clean, colorblind-safe publication palette (Okabe-Ito inspired)
MODE_ORDER = ["NO_CC", "SI", "OCC", "SSI", "AGENT_MVCC"]
MODE_LABELS = {
    "NO_CC": "NO_CC",
    "SI": "SI",
    "OCC": "OCC",
    "SSI": "SSI",
    "AGENT_MVCC": "AgentMVCC",
}
MODE_COLORS = {
    "NO_CC": "#D55E00",      # vermilion
    "SI": "#E69F00",         # amber
    "OCC": "#56B4E9",        # sky blue
    "SSI": "#0072B2",        # deep blue
    "AGENT_MVCC": "#009E73", # emerald green
}
MODE_MARKERS = {
    "NO_CC": "x",
    "SI": "^",
    "OCC": "s",
    "SSI": "D",
    "AGENT_MVCC": "o",
}

FAMILY_LABELS = {
    "budget_fulfillment": "Budget &\nFulfillment",
    "codebase_refactor": "Codebase\nRefactor",
    "telemetry_rollout": "Telemetry &\nRollout",
    "oncall_handoff": "On-Call\nHandoff",
    "mixed_enterprise": "Mixed\nEnterprise",
}

TIER_COLORS = {
    "DIRECT_COMMIT": "#4E79A7",
    "TIER1_COMMUTATIVE": "#59A14F",
    "TIER2_REBASE": "#F28E2B",
    "TIER3_REPLAN": "#B07AA1",
    "ABORT": "#E15759",
}
TIER_LABELS = {
    "DIRECT_COMMIT": "Direct Commit",
    "TIER1_COMMUTATIVE": "Tier 1: Commutativity",
    "TIER2_REBASE": "Tier 2: Det. Rebase",
    "TIER3_REPLAN": "Tier 3: Min-Ctx Re-plan",
    "ABORT": "Abort",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def plot_fig1_safety(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 1: Silent Corruption Rate & Write-Skew Violation Rate across modes at N=8."""
    overall = data["overall"]
    available_n = sorted({r["num_agents"] for r in overall})
    target_n = 8 if 8 in available_n else available_n[-1]
    rows = {r["mode"]: r for r in overall if r["num_agents"] == target_n}

    modes = [m for m in MODE_ORDER if m in rows]
    labels = [MODE_LABELS[m] for m in modes]
    corrupt_means = [rows[m]["silent_corruption_rate_pct"]["mean"] for m in modes]
    corrupt_stds = [rows[m]["silent_corruption_rate_pct"]["std"] for m in modes]
    skew_means = [rows[m]["write_skew_violation_rate_pct"]["mean"] for m in modes]
    skew_stds = [rows[m]["write_skew_violation_rate_pct"]["std"] for m in modes]

    x = np.arange(len(modes))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    b1 = ax.bar(
        x - width / 2,
        corrupt_means,
        width,
        yerr=corrupt_stds,
        capsize=3,
        label="Silent Corruption Rate (%)",
        color="#D55E00",
        edgecolor="#222222",
        linewidth=0.6,
    )
    b2 = ax.bar(
        x + width / 2,
        skew_means,
        width,
        yerr=skew_stds,
        capsize=3,
        label="Write-Skew Violation Rate (%)",
        color="#E69F00",
        edgecolor="#222222",
        linewidth=0.6,
        hatch="//",
    )

    for bars, stds in ((b1, corrupt_stds), (b2, skew_stds)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if h == 0.0 else "normal",
            )

    ax.set_ylabel("Violation Rate (%)")
    ax.set_title(f"Concurrency Safety Anomalies Across Isolation Modes (N = {target_n} Agents)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(105.0, max(corrupt_means + skew_means, default=0) + 15))
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    ax.set_axisbelow(True)

    _save_fig(fig, out_dir, "fig1_safety_anomalies")


def plot_fig2_throughput_scaling(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 2: Committed Throughput (txns/s) & Overall Commit Rate scaling across 2, 4, 8, 16 agents."""
    overall = data["overall"]
    agent_counts = sorted({r["num_agents"] for r in overall})
    lookup = {(r["mode"], r["num_agents"]): r for r in overall}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.3))

    for mode in MODE_ORDER:
        xs = [n for n in agent_counts if (mode, n) in lookup]
        if not xs:
            continue
        tputs = [lookup[(mode, n)]["throughput_txns_per_sec"]["mean"] for n in xs]
        tput_stds = [lookup[(mode, n)]["throughput_txns_per_sec"]["std"] for n in xs]
        commits = [lookup[(mode, n)]["overall_commit_rate_pct"]["mean"] for n in xs]
        commit_stds = [lookup[(mode, n)]["overall_commit_rate_pct"]["std"] for n in xs]

        ls = "--" if mode in ("NO_CC", "SI") else "-"
        lw = 2.2 if mode == "AGENT_MVCC" else 1.5
        ax1.errorbar(
            xs,
            tputs,
            yerr=tput_stds,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            marker=MODE_MARKERS[mode],
            linestyle=ls,
            linewidth=lw,
            markersize=5.5,
            capsize=3,
        )
        ax2.errorbar(
            xs,
            commits,
            yerr=commit_stds,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            marker=MODE_MARKERS[mode],
            linestyle=ls,
            linewidth=lw,
            markersize=5.5,
            capsize=3,
        )

    ax1.set_title("(a) Committed Throughput Scaling")
    ax1.set_xlabel("Concurrent Agents (N)")
    ax1.set_ylabel("Committed Throughput (txns/s)")
    ax1.set_xticks(agent_counts)
    ax1.set_ylim(bottom=0)

    ax2.set_title("(b) Overall Task Commit Rate")
    ax2.set_xlabel("Concurrent Agents (N)")
    ax2.set_ylabel("Committed Tasks (%)")
    ax2.set_xticks(agent_counts)
    ax2.set_ylim(0, 108)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.5, 1.06),
        frameon=True,
        facecolor="white",
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_throughput_scaling")


def plot_fig3_token_waste(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 3: Token Waste per Committed Task across 2, 4, 8, 16 agents (OCC vs SSI vs AgentMVCC)."""
    overall = data["overall"]
    agent_counts = sorted({r["num_agents"] for r in overall})
    lookup = {(r["mode"], r["num_agents"]): r for r in overall}

    compare_modes = ["OCC", "SSI", "AGENT_MVCC"]
    x = np.arange(len(agent_counts))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for idx, mode in enumerate(compare_modes):
        means = [
            lookup[(mode, n)]["token_waste_per_committed_task"]["mean"]
            for n in agent_counts
            if (mode, n) in lookup
        ]
        stds = [
            lookup[(mode, n)]["token_waste_per_committed_task"]["std"]
            for n in agent_counts
            if (mode, n) in lookup
        ]
        bars = ax.bar(
            x + (idx - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, val, sd in zip(bars, means, stds):
            ax.annotate(
                f"{val:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, val + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.9,
            )

    ax.set_title("Token Waste per Committed Task (Serializable Modes)")
    ax.set_xlabel("Concurrent Agents (N)")
    ax.set_ylabel("Wasted Tokens / Committed Task")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {n}" for n in agent_counts])
    ax.set_ylim(bottom=0)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.16)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")
    ax.set_axisbelow(True)

    _save_fig(fig, out_dir, "fig3_token_waste")


def plot_fig4_tier_breakdown_and_ablation(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 4: Two-panel figure: (a) Tier breakdown by workload family, (b) N=8 ablation study."""
    by_family = data["by_family"]
    available_n = sorted({r["num_agents"] for r in by_family})
    target_n = 8 if 8 in available_n else available_n[-1]

    amvcc_fam = {
        r["family"]: r
        for r in by_family
        if r["mode"] == "AGENT_MVCC" and r["num_agents"] == target_n
    }
    families = [f for f in FAMILY_LABELS if f in amvcc_fam]
    tier_order = [
        "DIRECT_COMMIT",
        "TIER1_COMMUTATIVE",
        "TIER2_REBASE",
        "TIER3_REPLAN",
        "ABORT",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7))

    # Panel (a): Stacked bar of resolution tiers by workload family
    x = np.arange(len(families))
    bottom = np.zeros(len(families))
    for tier in tier_order:
        vals = np.array([amvcc_fam[f]["tier_pcts_mean"][tier] for f in families])
        ax1.bar(
            x,
            vals,
            bottom=bottom,
            width=0.58,
            label=TIER_LABELS[tier],
            color=TIER_COLORS[tier],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += vals

    ax1.set_title(f"(a) AgentMVCC Resolution Tiers by Family (N = {target_n})")
    ax1.set_ylabel("Share of Commit Attempts (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([FAMILY_LABELS[f] for f in families], fontsize=8.0)
    ax1.set_ylim(0, 105)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=True,
        facecolor="white",
        fontsize=7.8,
    )
    ax1.set_axisbelow(True)

    # Panel (b): Ablation study at N=8 (Token Waste & Throughput)
    ablation = data.get("ablation_n8", [])
    if ablation:
        ab_labels_map = {
            "SSI": "SSI\n(No Resolver)",
            "AGENT_MVCC_T1": "+Tier 1\n(Commute)",
            "AGENT_MVCC_T1_T2": "+Tier 1–2\n(+Rebase)",
            "AGENT_MVCC_FULL": "Full\n(Tier 1–3)",
        }
        ab_x = np.arange(len(ablation))
        ab_names = [ab_labels_map.get(r["mode"], r["mode"]) for r in ablation]
        ab_tokens = [r["token_waste_per_committed_task"]["mean"] for r in ablation]
        ab_tokens_std = [r["token_waste_per_committed_task"]["std"] for r in ablation]
        ab_tput = [r["throughput_txns_per_sec"]["mean"] for r in ablation]

        bars = ax2.bar(
            ab_x,
            ab_tokens,
            width=0.52,
            yerr=ab_tokens_std,
            capsize=3,
            color=["#0072B2", "#59A14F", "#F28E2B", "#009E73"],
            edgecolor="#222222",
            linewidth=0.6,
            label="Token Waste / Committed Task",
        )
        for bar, val, sd in zip(bars, ab_tokens, ab_tokens_std):
            ax2.annotate(
                f"{val:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, val + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        ax2.set_ylabel("Wasted Tokens / Committed Task", color="#222222")
        ax2.set_xticks(ab_x)
        ax2.set_xticklabels(ab_names, fontsize=8.0)
        ax2.set_title("(b) Resolution Tier Ablation (N = 8 Agents)")
        ax2.set_ylim(0, max(ab_tokens) * 1.22 if ab_tokens else 100)
        ax2.set_axisbelow(True)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.grid(False)
        ax2_r.plot(
            ab_x,
            ab_tput,
            color="#D55E00",
            marker="o",
            linewidth=2.0,
            markersize=6,
            label="Throughput (txns/s)",
        )
        ax2_r.set_ylabel("Throughput (txns/s)", color="#D55E00")
        ax2_r.tick_params(axis="y", labelcolor="#D55E00")
        ax2_r.set_ylim(0, max(ab_tput) * 1.25 if ab_tput else 100)

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(
            h1 + h2,
            l1 + l2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=1,
            frameon=True,
            facecolor="white",
            fontsize=7.8,
        )

    fig.tight_layout(w_pad=2.8)
    _save_fig(fig, out_dir, "fig4_tier_breakdown_ablation")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot MultiAgent-CrossState-Bench results.")
    parser.add_argument(
        "--input",
        type=str,
        default="benchmarks/results/benchmark_summary.json",
        help="Path to benchmark_summary.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="paper/figures",
        help="Directory to write PDF and PNG figures",
    )
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.is_absolute():
        in_path = REPO_ROOT / in_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(in_path.read_text(encoding="utf-8"))
    _configure_style()
    plot_fig1_safety(data, out_dir)
    plot_fig2_throughput_scaling(data, out_dir)
    plot_fig3_token_waste(data, out_dir)
    plot_fig4_tier_breakdown_and_ablation(data, out_dir)
    print(f"Generated 4 publication figures (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    main()
