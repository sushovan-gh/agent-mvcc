"""CLI runner for MultiAgent-CrossState-Bench.

Runs seeded, multi-threaded cross-state concurrency benchmarks across
NO_CC, SI, OCC, SSI, and AGENT_MVCC for N in {2, 4, 8, 16} agents, plus
an optional N=8 resolution-tier ablation study.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import numpy as np

# Ensure src/ is importable if run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.workloads import (
    ABLATION_MODES,
    FAMILIES,
    FAMILY_STEPS,
    MAX_RETRIES,
    REPLAN_RESPONSE_TOKENS,
    STANDARD_MODES,
    TOKENS_PER_STEP,
    BenchmarkModeConfig,
    WorkflowResult,
    build_workflow_suite,
)


def _aggregate_workflow_results(results: list[WorkflowResult]) -> dict[str, Any]:
    n_wf = len(results)
    guarded = [r for r in results if r.invariant_guarded]
    n_guarded = len(guarded)

    total_tasks = sum(r.total_tasks for r in results)
    committed_tasks = sum(r.committed_tasks for r in results)
    first_attempt = sum(r.first_attempt_commits for r in results)
    total_attempts = sum(r.total_attempts for r in results)
    total_aborts = sum(r.total_aborts for r in results)
    wasted_tokens = sum(r.wasted_tokens for r in results)
    replan_tokens = sum(r.replan_tokens for r in results)
    wall_time_s = sum(r.wall_time_s for r in results)

    corrupt_wf = sum(1 for r in results if r.silent_corruption)
    skew_wf = sum(1 for r in guarded if r.write_skew_violation)

    tier_counts = {
        "DIRECT_COMMIT": 0,
        "TIER1_COMMUTATIVE": 0,
        "TIER2_REBASE": 0,
        "TIER3_REPLAN": 0,
        "ABORT": 0,
    }
    all_latencies: list[float] = []
    for r in results:
        for k, v in r.tier_counts.items():
            tier_counts[k] = tier_counts.get(k, 0) + v
        all_latencies.extend(r.commit_latencies_ms)

    denom_attempts = max(1, sum(tier_counts.values()))
    tier_pcts = {k: (v / denom_attempts) * 100.0 for k, v in tier_counts.items()}

    if all_latencies:
        arr = np.array(all_latencies, dtype=float)
        p50, p95, p99 = (
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 95)),
            float(np.percentile(arr, 99)),
        )
    else:
        p50 = p95 = p99 = 0.0

    return {
        "num_workflows": n_wf,
        "num_guarded_workflows": n_guarded,
        "total_tasks": total_tasks,
        "committed_tasks": committed_tasks,
        "first_attempt_commits": first_attempt,
        "total_attempts": total_attempts,
        "total_aborts": total_aborts,
        "silent_corruption_rate_pct": (corrupt_wf / max(1, n_wf)) * 100.0,
        "write_skew_violation_rate_pct": (skew_wf / max(1, n_guarded)) * 100.0,
        "throughput_txns_per_sec": committed_tasks / max(1e-9, wall_time_s),
        "first_attempt_commit_rate_pct": (first_attempt / max(1, total_tasks)) * 100.0,
        "overall_commit_rate_pct": (committed_tasks / max(1, total_tasks)) * 100.0,
        "token_waste_per_committed_task": wasted_tokens / max(1, committed_tasks),
        "total_wasted_tokens": wasted_tokens,
        "total_replan_tokens": replan_tokens,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "latency_p99_ms": p99,
        "wall_time_s": wall_time_s,
        "tier_counts": tier_counts,
        "tier_pcts": tier_pcts,
    }


def _summarize_across_seeds(seed_aggs: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = [
        "silent_corruption_rate_pct",
        "write_skew_violation_rate_pct",
        "throughput_txns_per_sec",
        "first_attempt_commit_rate_pct",
        "overall_commit_rate_pct",
        "token_waste_per_committed_task",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
    ]
    out: dict[str, Any] = {
        "num_seeds": len(seed_aggs),
        "num_workflows_per_seed": seed_aggs[0]["num_workflows"],
        "total_tasks_per_seed": seed_aggs[0]["total_tasks"],
    }
    for k in scalar_keys:
        vals = [a[k] for a in seed_aggs]
        out[k] = {
            "mean": float(statistics.mean(vals)),
            "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        }

    tier_keys = [
        "DIRECT_COMMIT",
        "TIER1_COMMUTATIVE",
        "TIER2_REBASE",
        "TIER3_REPLAN",
        "ABORT",
    ]
    out["tier_counts_sum"] = {
        tk: int(sum(a["tier_counts"][tk] for a in seed_aggs)) for tk in tier_keys
    }
    out["tier_pcts_mean"] = {
        tk: float(statistics.mean([a["tier_pcts"][tk] for a in seed_aggs]))
        for tk in tier_keys
    }
    return out


def run_config_sweep(
    modes: tuple[BenchmarkModeConfig, ...],
    agent_counts: list[int],
    seeds: list[int],
    workflows_per_family: int,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run all (mode, num_agents, seed) sweeps and return overall & per-family records."""
    suite = build_workflow_suite(workflows_per_family=workflows_per_family)
    overall_records: list[dict[str, Any]] = []
    family_records: list[dict[str, Any]] = []

    for num_agents in agent_counts:
        for cfg in modes:
            t_start = time.perf_counter()
            seed_overall: list[dict[str, Any]] = []
            seed_by_family: dict[str, list[dict[str, Any]]] = {f: [] for f in FAMILIES}

            for seed in seeds:
                wf_results: list[WorkflowResult] = []
                for idx, (family, _variant, runner) in enumerate(suite):
                    wf_seed = seed * 10000 + num_agents * 100 + idx
                    wf_results.append(runner(cfg, num_agents, wf_seed))

                seed_overall.append(_aggregate_workflow_results(wf_results))
                for fam in FAMILIES:
                    fam_res = [r for r in wf_results if r.family == fam]
                    seed_by_family[fam].append(_aggregate_workflow_results(fam_res))

            summary = _summarize_across_seeds(seed_overall)
            summary["mode"] = cfg.label
            summary["num_agents"] = num_agents
            overall_records.append(summary)

            for fam in FAMILIES:
                fam_summary = _summarize_across_seeds(seed_by_family[fam])
                fam_summary["mode"] = cfg.label
                fam_summary["num_agents"] = num_agents
                fam_summary["family"] = fam
                family_records.append(fam_summary)

            if verbose:
                elapsed = time.perf_counter() - t_start
                print(
                    f"[N={num_agents:2d}] {cfg.label:16s} | "
                    f"Corrupt={summary['silent_corruption_rate_pct']['mean']:5.1f}% | "
                    f"Skew={summary['write_skew_violation_rate_pct']['mean']:5.1f}% | "
                    f"Commit={summary['overall_commit_rate_pct']['mean']:5.1f}% "
                    f"(1st={summary['first_attempt_commit_rate_pct']['mean']:5.1f}%) | "
                    f"Tput={summary['throughput_txns_per_sec']['mean']:7.1f} tx/s | "
                    f"TokWaste={summary['token_waste_per_committed_task']['mean']:7.1f} | "
                    f"p50={summary['latency_p50_ms']['mean']:.2f}ms ({elapsed:.1f}s)",
                    flush=True,
                )

    return overall_records, family_records


def _write_csv(path: Path, rows: list[dict[str, Any]], include_family: bool = False) -> None:
    fieldnames = ["mode", "num_agents"]
    if include_family:
        fieldnames.append("family")
    fieldnames.extend([
        "silent_corruption_pct_mean",
        "silent_corruption_pct_std",
        "write_skew_pct_mean",
        "write_skew_pct_std",
        "throughput_txns_s_mean",
        "throughput_txns_s_std",
        "first_attempt_commit_pct_mean",
        "overall_commit_pct_mean",
        "token_waste_per_committed_mean",
        "token_waste_per_committed_std",
        "latency_p50_ms_mean",
        "latency_p95_ms_mean",
        "latency_p99_ms_mean",
        "tier_direct_pct",
        "tier_t1_pct",
        "tier_t2_pct",
        "tier_t3_pct",
        "tier_abort_pct",
    ])
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            flat = {
                "mode": r["mode"],
                "num_agents": r["num_agents"],
                "silent_corruption_pct_mean": round(r["silent_corruption_rate_pct"]["mean"], 3),
                "silent_corruption_pct_std": round(r["silent_corruption_rate_pct"]["std"], 3),
                "write_skew_pct_mean": round(r["write_skew_violation_rate_pct"]["mean"], 3),
                "write_skew_pct_std": round(r["write_skew_violation_rate_pct"]["std"], 3),
                "throughput_txns_s_mean": round(r["throughput_txns_per_sec"]["mean"], 3),
                "throughput_txns_s_std": round(r["throughput_txns_per_sec"]["std"], 3),
                "first_attempt_commit_pct_mean": round(r["first_attempt_commit_rate_pct"]["mean"], 3),
                "overall_commit_pct_mean": round(r["overall_commit_rate_pct"]["mean"], 3),
                "token_waste_per_committed_mean": round(r["token_waste_per_committed_task"]["mean"], 3),
                "token_waste_per_committed_std": round(r["token_waste_per_committed_task"]["std"], 3),
                "latency_p50_ms_mean": round(r["latency_p50_ms"]["mean"], 4),
                "latency_p95_ms_mean": round(r["latency_p95_ms"]["mean"], 4),
                "latency_p99_ms_mean": round(r["latency_p99_ms"]["mean"], 4),
                "tier_direct_pct": round(r["tier_pcts_mean"]["DIRECT_COMMIT"], 3),
                "tier_t1_pct": round(r["tier_pcts_mean"]["TIER1_COMMUTATIVE"], 3),
                "tier_t2_pct": round(r["tier_pcts_mean"]["TIER2_REBASE"], 3),
                "tier_t3_pct": round(r["tier_pcts_mean"]["TIER3_REPLAN"], 3),
                "tier_abort_pct": round(r["tier_pcts_mean"]["ABORT"], 3),
            }
            if include_family:
                flat["family"] = r["family"]
            writer.writerow(flat)


def _compute_token_reductions(overall_records: list[dict[str, Any]]) -> dict[str, Any]:
    by_n: dict[int, dict[str, float]] = {}
    for r in overall_records:
        by_n.setdefault(r["num_agents"], {})[r["mode"]] = r["token_waste_per_committed_task"]["mean"]

    reductions: dict[str, Any] = {}
    for n, mode_map in sorted(by_n.items()):
        amvcc = mode_map.get("AGENT_MVCC", 0.0)
        occ = mode_map.get("OCC", 0.0)
        ssi = mode_map.get("SSI", 0.0)
        reductions[str(n)] = {
            "agent_mvcc_tokens": round(amvcc, 2),
            "occ_tokens": round(occ, 2),
            "ssi_tokens": round(ssi, 2),
            "reduction_vs_occ_pct": round(((occ - amvcc) / occ * 100.0) if occ > 0 else 0.0, 2),
            "reduction_vs_ssi_pct": round(((ssi - amvcc) / ssi * 100.0) if ssi > 0 else 0.0, 2),
        }
    return reductions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MultiAgent-CrossState-Bench.")
    parser.add_argument(
        "--agents",
        type=str,
        default="2,4,8,16",
        help="Comma-separated list of concurrent agent counts (default: 2,4,8,16).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Comma-separated random seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--workflows-per-family",
        type=int,
        default=24,
        help="Workflows per family per sweep (default: 24 -> 120 workflows total).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Also run the N=8 resolution-tier ablation study.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmarks/results",
        help="Directory to save JSON and CSV results.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    agent_counts = [int(x.strip()) for x in args.agents.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== MultiAgent-CrossState-Bench ===\n"
        f"Agents: {agent_counts} | Seeds: {seeds} | "
        f"Workflows/sweep: {args.workflows_per_family * len(FAMILIES)} "
        f"({args.workflows_per_family}/family x {len(FAMILIES)} families)",
        flush=True,
    )

    overall_records, family_records = run_config_sweep(
        modes=STANDARD_MODES,
        agent_counts=agent_counts,
        seeds=seeds,
        workflows_per_family=args.workflows_per_family,
        verbose=True,
    )

    ablation_records: list[dict[str, Any]] = []
    if args.ablation:
        print("\n=== Ablation Study (N=8 Agents) ===", flush=True)
        ablation_records, _ = run_config_sweep(
            modes=ABLATION_MODES,
            agent_counts=[8],
            seeds=seeds,
            workflows_per_family=args.workflows_per_family,
            verbose=True,
        )

    payload: dict[str, Any] = {
        "metadata": {
            "benchmark": "MultiAgent-CrossState-Bench",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "agent_counts": agent_counts,
            "seeds": seeds,
            "workflows_per_family": args.workflows_per_family,
            "workflows_per_sweep": args.workflows_per_family * len(FAMILIES),
            "families": list(FAMILIES),
            "token_cost_model": {
                "tokens_per_step": TOKENS_PER_STEP,
                "family_steps": FAMILY_STEPS,
                "replan_response_tokens": REPLAN_RESPONSE_TOKENS,
                "max_retries": MAX_RETRIES,
                "tier1_extra_tokens": 0,
                "tier2_extra_tokens": 0,
            },
        },
        "overall": overall_records,
        "by_family": family_records,
        "token_reductions": _compute_token_reductions(overall_records),
        "ablation_n8": ablation_records,
    }

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    _write_csv(out_dir / "benchmark_overall.csv", overall_records, include_family=False)
    _write_csv(out_dir / "benchmark_by_family.csv", family_records, include_family=True)
    if ablation_records:
        _write_csv(out_dir / "ablation_n8.csv", ablation_records, include_family=False)

    print(f"\nSaved benchmark results to {out_dir}", flush=True)
    return payload


if __name__ == "__main__":
    main()
