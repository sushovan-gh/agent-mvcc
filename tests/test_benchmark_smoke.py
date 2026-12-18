"""Fast smoke test for MultiAgent-CrossState-Bench runner and oracle verifiers."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import IsolationMode
from benchmarks.cross_state_bench import main as bench_main
from benchmarks.plot_results import main as plot_main


def test_si_detects_whole_file_ww_conflict_on_git_fs(tmp_path: Path):
    """Regression test: SI must reject concurrent full-file overwrites on GitFSAdapter."""
    base = "def f1():\n    return 1\n\ndef f2():\n    return 2\n"
    t1_src = "def f1():\n    return 10\n\ndef f2():\n    return 2\n"
    t2_src = "def f1():\n    return 1\n\ndef f2():\n    return 20\n"

    coord = TransactionCoordinator(mode=IsolationMode.SI)
    fs = GitFSAdapter(tmp_path / "repo")
    fs.seed_file("mod.py", base)
    coord.register_adapter(fs)

    t1 = coord.begin("a1")
    t2 = coord.begin("a2")
    fs.read_file(t1, "mod.py")
    fs.read_file(t2, "mod.py")
    fs.write_file(t1, "mod.py", t1_src)
    fs.write_file(t2, "mod.py", t2_src)

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)
    assert r1.committed
    assert not r2.committed
    assert "return 10" in (fs.get_committed_file("mod.py") or "")


def test_benchmark_smoke_and_safety_oracles(tmp_path: Path):
    out_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"

    payload = bench_main([
        "--agents", "2,4",
        "--seeds", "42",
        "--workflows-per-family", "4",
        "--ablation",
        "--output-dir", str(out_dir),
    ])

    assert (out_dir / "benchmark_summary.json").exists()
    assert (out_dir / "benchmark_overall.csv").exists()
    assert (out_dir / "benchmark_by_family.csv").exists()
    assert (out_dir / "ablation_n8.csv").exists()

    by_key = {(r["mode"], r["num_agents"]): r for r in payload["overall"]}

    # NO_CC exhibits measurable silent corruption and write-skew violations
    assert by_key[("NO_CC", 4)]["silent_corruption_rate_pct"]["mean"] > 0.0
    assert by_key[("NO_CC", 4)]["write_skew_violation_rate_pct"]["mean"] > 0.0

    # SI eliminates single-row/file silent corruption but still suffers write-skew
    assert by_key[("SI", 4)]["silent_corruption_rate_pct"]["mean"] == 0.0
    assert by_key[("SI", 4)]["write_skew_violation_rate_pct"]["mean"] > 0.0

    # OCC, SSI, and AGENT_MVCC guarantee 0% silent corruption and 0% write-skew
    for mode in ("OCC", "SSI", "AGENT_MVCC"):
        for n in (2, 4):
            assert by_key[(mode, n)]["silent_corruption_rate_pct"]["mean"] == 0.0
            assert by_key[(mode, n)]["write_skew_violation_rate_pct"]["mean"] == 0.0

    # AGENT_MVCC drastically reduces token waste vs OCC and SSI
    assert (
        by_key[("AGENT_MVCC", 4)]["token_waste_per_committed_task"]["mean"]
        < by_key[("SSI", 4)]["token_waste_per_committed_task"]["mean"] * 0.2
    )

    # Verify plotting script runs cleanly on generated JSON
    plot_main([
        "--input", str(out_dir / "benchmark_summary.json"),
        "--out-dir", str(fig_dir),
    ])
    for stem in (
        "fig1_safety_anomalies",
        "fig2_throughput_scaling",
        "fig3_token_waste",
        "fig4_tier_breakdown_ablation",
    ):
        assert (fig_dir / f"{stem}.pdf").exists()
        assert (fig_dir / f"{stem}.png").exists()
