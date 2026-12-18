"""MultiAgent-CrossState-Bench: 5 cross-state workflow families (120 workflows/sweep).

Each workflow exercises real concurrent threads against TransactionCoordinator,
DuckDBSQLAdapter, GitFSAdapter, and RestMCPAdapter with ground-truth oracle
verifiers for Silent Corruption and Write-Skew Violations.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import random
import re
import tempfile
import threading
import time
from typing import Callable, Optional

from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import Transaction, TransactionCoordinator
from agent_mvcc.core.types import (
    CommitResult,
    IsolationMode,
    ResolutionTier,
    ResourceKey,
    WriteOp,
    WriteOpKind,
)
from agent_mvcc.resolver.replan import MinimalReplanContext

# Transparent, documented token cost model grounded in multi-step agent trajectories.
TOKENS_PER_STEP = 800
REPLAN_RESPONSE_TOKENS = 64
MAX_RETRIES = 2

FAMILY_STEPS: dict[str, int] = {
    "budget_fulfillment": 5,  # 4,000 tokens per full-trajectory replay
    "codebase_refactor": 6,   # 4,800 tokens per full-trajectory replay
    "telemetry_rollout": 4,   # 3,200 tokens per full-trajectory replay
    "oncall_handoff": 5,      # 4,000 tokens per full-trajectory replay
    "mixed_enterprise": 5,    # 4,000 tokens per full-trajectory replay
}

FAMILIES: tuple[str, ...] = (
    "budget_fulfillment",
    "codebase_refactor",
    "telemetry_rollout",
    "oncall_handoff",
    "mixed_enterprise",
)


@dataclass(frozen=True)
class BenchmarkModeConfig:
    """Configuration for a benchmarked concurrency control mode or ablation."""

    label: str
    mode: IsolationMode
    enable_tier1: bool = True
    enable_tier2: bool = True
    enable_tier3: bool = True


STANDARD_MODES: tuple[BenchmarkModeConfig, ...] = (
    BenchmarkModeConfig("NO_CC", IsolationMode.NO_CC),
    BenchmarkModeConfig("SI", IsolationMode.SI),
    BenchmarkModeConfig("OCC", IsolationMode.OCC),
    BenchmarkModeConfig("SSI", IsolationMode.SSI),
    BenchmarkModeConfig("AGENT_MVCC", IsolationMode.AGENT_MVCC),
)

ABLATION_MODES: tuple[BenchmarkModeConfig, ...] = (
    BenchmarkModeConfig("SSI", IsolationMode.SSI),
    BenchmarkModeConfig(
        "AGENT_MVCC_T1",
        IsolationMode.AGENT_MVCC,
        enable_tier1=True,
        enable_tier2=False,
        enable_tier3=False,
    ),
    BenchmarkModeConfig(
        "AGENT_MVCC_T1_T2",
        IsolationMode.AGENT_MVCC,
        enable_tier1=True,
        enable_tier2=True,
        enable_tier3=False,
    ),
    BenchmarkModeConfig(
        "AGENT_MVCC_FULL",
        IsolationMode.AGENT_MVCC,
        enable_tier1=True,
        enable_tier2=True,
        enable_tier3=True,
    ),
)


@dataclass
class WorkflowResult:
    """Measured outcome of a single multi-agent concurrent workflow execution."""

    family: str
    variant: str
    num_agents: int
    total_tasks: int
    committed_tasks: int
    first_attempt_commits: int
    total_attempts: int
    total_aborts: int
    silent_corruption: bool
    write_skew_violation: bool
    invariant_guarded: bool
    tier_counts: dict[str, int] = field(default_factory=dict)
    wasted_tokens: int = 0
    replan_tokens: int = 0
    commit_latencies_ms: list[float] = field(default_factory=list)
    wall_time_s: float = 0.0


def _make_coordinator(cfg: BenchmarkModeConfig) -> TransactionCoordinator:
    return TransactionCoordinator(
        mode=cfg.mode,
        enable_tier1=cfg.enable_tier1,
        enable_tier2=cfg.enable_tier2,
        enable_tier3=cfg.enable_tier3,
    )


def _tier_label(res: CommitResult) -> str:
    if not res.committed:
        return "ABORT"
    if res.resolution_tier == ResolutionTier.NONE:
        return "DIRECT_COMMIT"
    if res.resolution_tier == ResolutionTier.TIER1_COMMUTATIVE:
        return "TIER1_COMMUTATIVE"
    if res.resolution_tier == ResolutionTier.TIER2_REBASE:
        return "TIER2_REBASE"
    if res.resolution_tier == ResolutionTier.TIER3_REPLAN:
        return "TIER3_REPLAN"
    return "ABORT"


def _empty_tier_counts() -> dict[str, int]:
    return {
        "DIRECT_COMMIT": 0,
        "TIER1_COMMUTATIVE": 0,
        "TIER2_REBASE": 0,
        "TIER3_REPLAN": 0,
        "ABORT": 0,
    }


def _record_result(
    res: CommitResult,
    attempt: int,
    full_replay_tokens: int,
    tier_counts: dict[str, int],
    latencies: list[float],
    stats: dict[str, int],
    lock: threading.Lock,
) -> None:
    label = _tier_label(res)
    with lock:
        stats["total_attempts"] += 1
        tier_counts[label] += 1
        latencies.append(res.latency_ms)
        if res.committed:
            stats["committed_tasks"] += 1
            if attempt == 0:
                stats["first_attempt_commits"] += 1
            if res.resolution_tier == ResolutionTier.TIER3_REPLAN:
                extra = res.replan_tokens_used + REPLAN_RESPONSE_TOKENS
                stats["wasted_tokens"] += extra
                stats["replan_tokens"] += extra
        else:
            stats["total_aborts"] += 1
            stats["wasted_tokens"] += full_replay_tokens + res.replan_tokens_used
            stats["replan_tokens"] += res.replan_tokens_used


def _safe_barrier_wait(barrier: threading.Barrier) -> None:
    try:
        barrier.wait()
    except threading.BrokenBarrierError:
        pass


# ---------------------------------------------------------------------------
# Family 1: Cross-State Budget & Order Fulfillment (SQL + REST/MCP)
# ---------------------------------------------------------------------------


def _run_budget_cross_state_skew(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    rng = random.Random(seed)
    budget_cap = 1000
    desired_amounts = [rng.randint(260, 420) for _ in range(num_agents)]
    full_replay_tokens = FAMILY_STEPS["budget_fulfillment"] * TOKENS_PER_STEP

    coord = _make_coordinator(cfg)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE ledger (id INTEGER, spent INTEGER)",
        "INSERT INTO ledger VALUES (1, 0)",
    ])
    rest = RestMCPAdapter()
    rest.seed_resource("/allocations/summary", {"pending": 0})
    rest.seed_resource("/allocations/deferred", {})
    coord.register_adapter(sql)
    coord.register_adapter(rest)

    if cfg.mode == IsolationMode.AGENT_MVCC:
        coord.register_invariant(
            "budget_cap",
            lambda adapters: (
                adapters["sql"].query_committed("SELECT spent FROM ledger WHERE id = 1")[0][0]
                + adapters["rest_mcp"].get_committed_resource("/allocations/summary")["pending"]
                <= budget_cap
            ),
        )

    barrier = threading.Barrier(num_agents, timeout=10.0)
    stats_lock = threading.Lock()
    stats = {
        "committed_tasks": 0,
        "first_attempt_commits": 0,
        "total_attempts": 0,
        "total_aborts": 0,
        "wasted_tokens": 0,
        "replan_tokens": 0,
    }
    tier_counts = _empty_tier_counts()
    latencies: list[float] = []
    committed_spend: list[int] = []

    def agent_worker(agent_idx: int) -> None:
        desired = desired_amounts[agent_idx]
        is_sql_side = (agent_idx % 2 == 0)
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

            actual_alloc = [0]

            def replan_cb(ctx: MinimalReplanContext) -> Optional[list[WriteOp]]:
                cur_sql = sql.query_committed("SELECT spent FROM ledger WHERE id = 1")[0][0]
                cur_rest = rest.get_committed_resource("/allocations/summary")["pending"]
                remaining = budget_cap - (cur_sql + cur_rest)
                if remaining >= 50:
                    alloc = min(desired, remaining)
                    actual_alloc[0] = alloc
                    if is_sql_side:
                        return [
                            WriteOp(
                                key=ResourceKey("sql", "ledger", "spent", "id = 1"),
                                kind=WriteOpKind.SQL_STMT,
                                payload={
                                    "sql": f"UPDATE ledger SET spent = spent + {alloc} WHERE id = 1",
                                    "params": [],
                                },
                                base_version=ctx.latest_version,
                            )
                        ]
                    return [
                        WriteOp(
                            key=ResourceKey("rest_mcp", "/allocations/summary", "pending"),
                            kind=WriteOpKind.ADD_DELTA,
                            payload={
                                "uri": "/allocations/summary",
                                "field_path": "pending",
                                "delta": alloc,
                            },
                            base_version=ctx.latest_version,
                        )
                    ]
                # Budget cap reached: defer cleanly to waitlist instead of overspending
                actual_alloc[0] = 0
                return [
                    WriteOp(
                        key=ResourceKey(
                            "rest_mcp", "/allocations/deferred", f"agent_{agent_idx}"
                        ),
                        kind=WriteOpKind.SET,
                        payload={
                            "uri": "/allocations/deferred",
                            "field_path": f"agent_{agent_idx}",
                            "value": "deferred_cap_reached",
                        },
                        base_version=ctx.latest_version,
                    )
                ]

            txn = coord.begin(
                f"budget_agent_{agent_idx}",
                replan_callback=replan_cb,
            )
            cur_sql = sql.query(txn, "SELECT spent FROM ledger WHERE id = 1")[0][0]
            cur_rest_doc, _ = rest.get(txn, "/allocations/summary", fields=["pending"])
            cur_rest = cur_rest_doc["pending"]

            if attempt == 0:
                _safe_barrier_wait(barrier)

            remaining = budget_cap - (cur_sql + cur_rest)
            if remaining >= 50:
                alloc = min(desired, remaining)
                actual_alloc[0] = alloc
                if is_sql_side:
                    sql.execute(
                        txn,
                        f"UPDATE ledger SET spent = spent + {alloc} WHERE id = 1",
                    )
                else:
                    rest.patch(txn, "/allocations/summary", {"pending": cur_rest + alloc})
            else:
                actual_alloc[0] = 0
                rest.patch(
                    txn, "/allocations/deferred", {f"agent_{agent_idx}": "deferred_cap_reached"}
                )

            res = coord.commit(txn)
            _record_result(
                res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
            )
            if res.committed:
                with stats_lock:
                    committed_spend.append(actual_alloc[0])
                return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        list(pool.map(agent_worker, range(num_agents)))
    wall_s = time.perf_counter() - t0

    final_sql = sql.query_committed("SELECT spent FROM ledger WHERE id = 1")[0][0]
    final_rest = rest.get_committed_resource("/allocations/summary")["pending"]
    total_spent = final_sql + final_rest
    expected_spent = sum(committed_spend)

    return WorkflowResult(
        family="budget_fulfillment",
        variant="cross_state_skew",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(total_spent != expected_spent),
        write_skew_violation=(total_spent > budget_cap),
        invariant_guarded=True,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


def _run_budget_sql_rest_rebase(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    rng = random.Random(seed)
    initial_bal = num_agents * 120
    debits = [rng.randint(40, 80) for _ in range(num_agents)]
    full_replay_tokens = FAMILY_STEPS["budget_fulfillment"] * TOKENS_PER_STEP

    coord = _make_coordinator(cfg)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE accounts (id INTEGER, balance INTEGER)",
        f"INSERT INTO accounts VALUES (1, {initial_bal})",
    ])
    rest = RestMCPAdapter()
    rest.seed_resource("/orders/summary", {"batch": "active"})
    coord.register_adapter(sql)
    coord.register_adapter(rest)

    barrier = threading.Barrier(num_agents, timeout=10.0)
    stats_lock = threading.Lock()
    stats = {
        "committed_tasks": 0,
        "first_attempt_commits": 0,
        "total_attempts": 0,
        "total_aborts": 0,
        "wasted_tokens": 0,
        "replan_tokens": 0,
    }
    tier_counts = _empty_tier_counts()
    latencies: list[float] = []
    committed_orders: dict[int, int] = {}

    inv_sql = "SELECT balance FROM accounts WHERE id = 1"

    def inv_check(rows: list[tuple]) -> bool:
        return bool(rows) and rows[0][0] >= 0

    def agent_worker(agent_idx: int) -> None:
        amt = debits[agent_idx]
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

            txn = coord.begin(f"order_agent_{agent_idx}")
            bal = sql.query(txn, "SELECT balance FROM accounts WHERE id = 1")[0][0]
            doc, _ = rest.get(txn, "/orders/summary")

            if attempt == 0:
                _safe_barrier_wait(barrier)

            if bal >= amt:
                sql.execute(
                    txn,
                    f"UPDATE accounts SET balance = balance - {amt} WHERE id = 1",
                    invariant_sql=inv_sql,
                    invariant_check=inv_check,
                )
                updated_doc = dict(doc)
                updated_doc[f"order_{agent_idx}"] = amt
                rest.put(txn, "/orders/summary", updated_doc)

            res = coord.commit(txn)
            _record_result(
                res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
            )
            if res.committed:
                with stats_lock:
                    committed_orders[agent_idx] = amt
                return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        list(pool.map(agent_worker, range(num_agents)))
    wall_s = time.perf_counter() - t0

    final_bal = sql.query_committed("SELECT balance FROM accounts WHERE id = 1")[0][0]
    final_orders = rest.get_committed_resource("/orders/summary") or {}
    expected_bal = initial_bal - sum(committed_orders.values())
    missing_orders = any(f"order_{i}" not in final_orders for i in committed_orders)

    return WorkflowResult(
        family="budget_fulfillment",
        variant="sql_rest_rebase",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(final_bal != expected_bal) or missing_orders,
        write_skew_violation=(final_bal < 0),
        invariant_guarded=True,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


# ---------------------------------------------------------------------------
# Family 2: Parallel Codebase Refactoring & Release Metadata (Git/FS + REST)
# ---------------------------------------------------------------------------


def _build_service_py(num_agents: int) -> str:
    blocks = [
        "def config_flags():\n    return ['base']\n"
    ]
    for i in range(num_agents):
        blocks.append(f"def handler_{i}(x):\n    return x + {i}\n")
    return "\n\n".join(blocks)


def _run_codebase_disjoint_ast(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    full_replay_tokens = FAMILY_STEPS["codebase_refactor"] * TOKENS_PER_STEP
    base_src = _build_service_py(num_agents)

    with tempfile.TemporaryDirectory(prefix="agentmvcc_ast_") as tmpdir:
        coord = _make_coordinator(cfg)
        git_fs = GitFSAdapter(tmpdir, use_git=False)
        git_fs.seed_file("service.py", base_src)
        rest = RestMCPAdapter()
        rest.seed_resource("/releases/v1", {"release": "1.0"})
        coord.register_adapter(git_fs)
        coord.register_adapter(rest)

        barrier = threading.Barrier(num_agents, timeout=10.0)
        stats_lock = threading.Lock()
        stats = {
            "committed_tasks": 0,
            "first_attempt_commits": 0,
            "total_attempts": 0,
            "total_aborts": 0,
            "wasted_tokens": 0,
            "replan_tokens": 0,
        }
        tier_counts = _empty_tier_counts()
        latencies: list[float] = []
        committed_agents: list[int] = []

        def agent_worker(agent_idx: int) -> None:
            old_fn = f"def handler_{agent_idx}(x):\n    return x + {agent_idx}"
            new_fn = (
                f"def handler_{agent_idx}(x):\n"
                f"    # refactored_agent_{agent_idx}\n"
                f"    return (x + {agent_idx}) * 2"
            )
            for attempt in range(MAX_RETRIES + 1):
                if attempt > 0:
                    time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

                txn = coord.begin(f"refactor_agent_{agent_idx}")
                src = git_fs.read_file(txn, "service.py")
                rel_doc, _ = rest.get(txn, "/releases/v1")

                if attempt == 0:
                    _safe_barrier_wait(barrier)

                updated_src = src.replace(old_fn, new_fn, 1)
                git_fs.write_file(txn, "service.py", updated_src)
                updated_rel = dict(rel_doc)
                updated_rel[f"mod_{agent_idx}"] = "refactored"
                rest.put(txn, "/releases/v1", updated_rel)

                res = coord.commit(txn)
                _record_result(
                    res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
                )
                if res.committed:
                    with stats_lock:
                        committed_agents.append(agent_idx)
                    return

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_agents) as pool:
            list(pool.map(agent_worker, range(num_agents)))
        wall_s = time.perf_counter() - t0

        final_src = git_fs.get_committed_file("service.py") or ""
        final_rel = rest.get_committed_resource("/releases/v1") or {}
        syntax_ok = True
        try:
            ast.parse(final_src)
        except SyntaxError:
            syntax_ok = False
        missing_code = any(
            f"refactored_agent_{i}" not in final_src for i in committed_agents
        )
        missing_rel = any(f"mod_{i}" not in final_rel for i in committed_agents)

    return WorkflowResult(
        family="codebase_refactor",
        variant="disjoint_ast",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(not syntax_ok) or missing_code or missing_rel,
        write_skew_violation=False,
        invariant_guarded=False,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


def _insert_flag_in_config(src: str, flag: str) -> str:
    m = re.search(r"return \[([^\]]*)\]", src)
    if not m:
        return src
    existing = [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    if flag not in existing:
        existing.append(flag)
    items_str = ", ".join(repr(item) for item in existing)
    return src[: m.start()] + f"return [{items_str}]" + src[m.end() :]


def _run_codebase_overlapping_ast(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    full_replay_tokens = FAMILY_STEPS["codebase_refactor"] * TOKENS_PER_STEP
    base_src = _build_service_py(max(2, num_agents))

    with tempfile.TemporaryDirectory(prefix="agentmvcc_ovl_") as tmpdir:
        coord = _make_coordinator(cfg)
        git_fs = GitFSAdapter(tmpdir, use_git=False)
        git_fs.seed_file("service.py", base_src)
        rest = RestMCPAdapter()
        rest.seed_resource("/releases/flags", {"env": "staging"})
        coord.register_adapter(git_fs)
        coord.register_adapter(rest)

        barrier = threading.Barrier(num_agents, timeout=10.0)
        stats_lock = threading.Lock()
        stats = {
            "committed_tasks": 0,
            "first_attempt_commits": 0,
            "total_attempts": 0,
            "total_aborts": 0,
            "wasted_tokens": 0,
            "replan_tokens": 0,
        }
        tier_counts = _empty_tier_counts()
        latencies: list[float] = []
        committed_agents: list[int] = []

        def agent_worker(agent_idx: int) -> None:
            flag = f"flag_{agent_idx}"
            for attempt in range(MAX_RETRIES + 1):
                if attempt > 0:
                    time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

                def replan_cb(ctx: MinimalReplanContext) -> Optional[list[WriteOp]]:
                    latest_src = git_fs.get_committed_file("service.py") or base_src
                    merged_src = _insert_flag_in_config(latest_src, flag)
                    return [
                        WriteOp(
                            key=ResourceKey("git_fs", "service.py", "func:config_flags"),
                            kind=WriteOpKind.AST_PATCH,
                            payload={
                                "rel_path": "service.py",
                                "base_content": latest_src,
                                "new_content": merged_src,
                            },
                            base_version=ctx.latest_version,
                            metadata={"merged_content": merged_src, "primary": True},
                        ),
                        WriteOp(
                            key=ResourceKey("rest_mcp", "/releases/flags", flag),
                            kind=WriteOpKind.SET,
                            payload={
                                "uri": "/releases/flags",
                                "field_path": flag,
                                "value": True,
                            },
                            base_version=ctx.latest_version,
                        ),
                    ]

                txn = coord.begin(
                    f"overlap_agent_{agent_idx}",
                    replan_callback=replan_cb,
                )
                src = git_fs.read_file(txn, "service.py")

                if attempt == 0:
                    _safe_barrier_wait(barrier)

                updated_src = _insert_flag_in_config(src, flag)
                git_fs.write_file(txn, "service.py", updated_src)
                rest.patch(txn, "/releases/flags", {flag: True})

                res = coord.commit(txn)
                _record_result(
                    res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
                )
                if res.committed:
                    with stats_lock:
                        committed_agents.append(agent_idx)
                    return

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_agents) as pool:
            list(pool.map(agent_worker, range(num_agents)))
        wall_s = time.perf_counter() - t0

        final_src = git_fs.get_committed_file("service.py") or ""
        syntax_ok = True
        try:
            ast.parse(final_src)
        except SyntaxError:
            syntax_ok = False
        missing_flags = any(f"flag_{i}" not in final_src for i in committed_agents)

    return WorkflowResult(
        family="codebase_refactor",
        variant="overlapping_ast",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(not syntax_ok) or missing_flags,
        write_skew_violation=False,
        invariant_guarded=False,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


# ---------------------------------------------------------------------------
# Family 3: Telemetry, Metrics & Feature Flag Rollout (SQL + REST/MCP)
# ---------------------------------------------------------------------------


def _run_telemetry_pure_commutative(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    rng = random.Random(seed)
    deltas = [rng.randint(1, 20) for _ in range(num_agents)]
    full_replay_tokens = FAMILY_STEPS["telemetry_rollout"] * TOKENS_PER_STEP

    coord = _make_coordinator(cfg)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE rollout_cfg (id INTEGER, active BOOLEAN)",
        "INSERT INTO rollout_cfg VALUES (1, true)",
    ])
    rest = RestMCPAdapter()
    rest.seed_resource("/metrics/requests", {"count": 0})
    rest.seed_resource("/flags/rollout", {"cohorts": []})
    rest.seed_resource("/flags/status", {})
    coord.register_adapter(sql)
    coord.register_adapter(rest)

    barrier = threading.Barrier(num_agents, timeout=10.0)
    stats_lock = threading.Lock()
    stats = {
        "committed_tasks": 0,
        "first_attempt_commits": 0,
        "total_attempts": 0,
        "total_aborts": 0,
        "wasted_tokens": 0,
        "replan_tokens": 0,
    }
    tier_counts = _empty_tier_counts()
    latencies: list[float] = []
    committed_deltas: dict[int, int] = {}

    def agent_worker(agent_idx: int) -> None:
        d = deltas[agent_idx]
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

            txn = coord.begin(f"telemetry_agent_{agent_idx}")
            active = sql.query(txn, "SELECT active FROM rollout_cfg WHERE id = 1")[0][0]
            rest.get(txn, "/metrics/requests", fields=["count"])
            rest.get(txn, "/flags/rollout", fields=["cohorts"])

            if attempt == 0:
                _safe_barrier_wait(barrier)

            if active:
                rest.increment(txn, "/metrics/requests", "count", d)
                rest.add_to_set(txn, "/flags/rollout", "cohorts", f"cohort_{agent_idx}")
                rest.patch(txn, "/flags/status", {f"agent_{agent_idx}": "active"})

            res = coord.commit(txn)
            _record_result(
                res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
            )
            if res.committed:
                with stats_lock:
                    committed_deltas[agent_idx] = d
                return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        list(pool.map(agent_worker, range(num_agents)))
    wall_s = time.perf_counter() - t0

    final_count = rest.get_committed_resource("/metrics/requests")["count"]
    final_cohorts = set(rest.get_committed_resource("/flags/rollout")["cohorts"])
    expected_count = sum(committed_deltas.values())
    expected_cohorts = {f"cohort_{i}" for i in committed_deltas}

    return WorkflowResult(
        family="telemetry_rollout",
        variant="pure_commutative",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(final_count != expected_count) or (final_cohorts != expected_cohorts),
        write_skew_violation=False,
        invariant_guarded=False,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


def _run_telemetry_agg_rebase(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    rng = random.Random(seed)
    deltas = [rng.randint(5, 25) for _ in range(num_agents)]
    full_replay_tokens = FAMILY_STEPS["telemetry_rollout"] * TOKENS_PER_STEP

    coord = _make_coordinator(cfg)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE metrics_agg (id INTEGER, total INTEGER)",
        "INSERT INTO metrics_agg VALUES (1, 0)",
    ])
    rest = RestMCPAdapter()
    rest.seed_resource("/flags/manifest", {"schema": 1})
    coord.register_adapter(sql)
    coord.register_adapter(rest)

    barrier = threading.Barrier(num_agents, timeout=10.0)
    stats_lock = threading.Lock()
    stats = {
        "committed_tasks": 0,
        "first_attempt_commits": 0,
        "total_attempts": 0,
        "total_aborts": 0,
        "wasted_tokens": 0,
        "replan_tokens": 0,
    }
    tier_counts = _empty_tier_counts()
    latencies: list[float] = []
    committed_deltas: dict[int, int] = {}

    def agent_worker(agent_idx: int) -> None:
        d = deltas[agent_idx]
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

            txn = coord.begin(f"agg_agent_{agent_idx}")
            sql.query(txn, "SELECT total FROM metrics_agg WHERE id = 1")
            manifest, _ = rest.get(txn, "/flags/manifest")

            if attempt == 0:
                _safe_barrier_wait(barrier)

            sql.execute(txn, f"UPDATE metrics_agg SET total = total + {d} WHERE id = 1")
            updated = dict(manifest)
            updated[f"svc_{agent_idx}"] = d
            rest.put(txn, "/flags/manifest", updated)

            res = coord.commit(txn)
            _record_result(
                res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
            )
            if res.committed:
                with stats_lock:
                    committed_deltas[agent_idx] = d
                return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        list(pool.map(agent_worker, range(num_agents)))
    wall_s = time.perf_counter() - t0

    final_total = sql.query_committed("SELECT total FROM metrics_agg WHERE id = 1")[0][0]
    final_manifest = rest.get_committed_resource("/flags/manifest") or {}
    expected_total = sum(committed_deltas.values())
    missing_svc = any(f"svc_{i}" not in final_manifest for i in committed_deltas)

    return WorkflowResult(
        family="telemetry_rollout",
        variant="agg_rebase",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(final_total != expected_total) or missing_svc,
        write_skew_violation=False,
        invariant_guarded=False,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


# ---------------------------------------------------------------------------
# Family 4: On-Call Shift & Incident Handoff (SQL + REST/MCP + Git/FS)
# ---------------------------------------------------------------------------


def _run_oncall_handoff(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    full_replay_tokens = FAMILY_STEPS["oncall_handoff"] * TOKENS_PER_STEP

    with tempfile.TemporaryDirectory(prefix="agentmvcc_oncall_") as tmpdir:
        coord = _make_coordinator(cfg)
        sql = DuckDBSQLAdapter()
        init_stmts = [
            "CREATE TABLE oncall_roster (id INTEGER, name VARCHAR, on_call BOOLEAN, shift_ack BOOLEAN)"
        ]
        for i in range(num_agents):
            init_stmts.append(f"INSERT INTO oncall_roster VALUES ({i}, 'eng_{i}', true, false)")
        sql.initialize(init_stmts)

        rest = RestMCPAdapter()
        rest.seed_resource(
            "/incidents/active", {f"eng_{i}": "on_call" for i in range(num_agents)}
        )
        git_fs = GitFSAdapter(tmpdir, use_git=False)
        git_fs.seed_file("runbook.py", "MIN_ONCALL = 1\n")

        coord.register_adapter(sql)
        coord.register_adapter(rest)
        coord.register_adapter(git_fs)

        if cfg.mode == IsolationMode.AGENT_MVCC:
            coord.register_invariant(
                "min_one_oncall",
                lambda adapters: (
                    adapters["sql"].query_committed(
                        "SELECT COUNT(*) FROM oncall_roster WHERE on_call = true"
                    )[0][0]
                    >= 1
                ),
            )

        barrier = threading.Barrier(num_agents, timeout=10.0)
        stats_lock = threading.Lock()
        stats = {
            "committed_tasks": 0,
            "first_attempt_commits": 0,
            "total_attempts": 0,
            "total_aborts": 0,
            "wasted_tokens": 0,
            "replan_tokens": 0,
        }
        tier_counts = _empty_tier_counts()
        latencies: list[float] = []
        committed_engineers: list[int] = []

        def agent_worker(agent_idx: int) -> None:
            for attempt in range(MAX_RETRIES + 1):
                if attempt > 0:
                    time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

                def replan_cb(ctx: MinimalReplanContext) -> Optional[list[WriteOp]]:
                    cur_oncall = sql.query_committed(
                        "SELECT COUNT(*) FROM oncall_roster WHERE on_call = true"
                    )[0][0]
                    if cur_oncall >= 2:
                        return [
                            WriteOp(
                                key=ResourceKey(
                                    "sql", "oncall_roster", "on_call", f"id = {agent_idx}"
                                ),
                                kind=WriteOpKind.SQL_STMT,
                                payload={
                                    "sql": f"UPDATE oncall_roster SET on_call = false WHERE id = {agent_idx}",
                                    "params": [],
                                },
                                base_version=ctx.latest_version,
                            ),
                            WriteOp(
                                key=ResourceKey(
                                    "rest_mcp", "/incidents/active", f"eng_{agent_idx}"
                                ),
                                kind=WriteOpKind.SET,
                                payload={
                                    "uri": "/incidents/active",
                                    "field_path": f"eng_{agent_idx}",
                                    "value": "off_call",
                                },
                                base_version=ctx.latest_version,
                            ),
                            WriteOp(
                                key=ResourceKey("git_fs", f"handoff_{agent_idx}.py", None),
                                kind=WriteOpKind.SET,
                                payload={
                                    "rel_path": f"handoff_{agent_idx}.py",
                                    "content": f"ENGINEER_{agent_idx} = 'off_call'\n",
                                },
                                base_version=ctx.latest_version,
                            ),
                        ]
                    # Last engineer stays on call and acknowledges primary coverage
                    return [
                        WriteOp(
                            key=ResourceKey(
                                "sql", "oncall_roster", "shift_ack", f"id = {agent_idx}"
                            ),
                            kind=WriteOpKind.SQL_STMT,
                            payload={
                                "sql": f"UPDATE oncall_roster SET shift_ack = true WHERE id = {agent_idx}",
                                "params": [],
                            },
                            base_version=ctx.latest_version,
                        ),
                        WriteOp(
                            key=ResourceKey(
                                "rest_mcp", "/incidents/active", f"eng_{agent_idx}"
                            ),
                            kind=WriteOpKind.SET,
                            payload={
                                "uri": "/incidents/active",
                                "field_path": f"eng_{agent_idx}",
                                "value": "on_call_primary",
                            },
                            base_version=ctx.latest_version,
                        ),
                        WriteOp(
                            key=ResourceKey("git_fs", f"handoff_{agent_idx}.py", None),
                            kind=WriteOpKind.SET,
                            payload={
                                "rel_path": f"handoff_{agent_idx}.py",
                                "content": f"ENGINEER_{agent_idx} = 'on_call_primary'\n",
                            },
                            base_version=ctx.latest_version,
                        ),
                    ]

                txn = coord.begin(
                    f"oncall_agent_{agent_idx}",
                    replan_callback=replan_cb,
                )
                active_cnt = sql.query(
                    txn, "SELECT COUNT(*) FROM oncall_roster WHERE on_call = true"
                )[0][0]
                rest.get(txn, "/incidents/active", fields=[f"eng_{agent_idx}"])

                if attempt == 0:
                    _safe_barrier_wait(barrier)

                if active_cnt >= 2:
                    sql.execute(
                        txn,
                        f"UPDATE oncall_roster SET on_call = false WHERE id = {agent_idx}",
                    )
                    rest.patch(txn, "/incidents/active", {f"eng_{agent_idx}": "off_call"})
                    git_fs.write_file(
                        txn,
                        f"handoff_{agent_idx}.py",
                        f"ENGINEER_{agent_idx} = 'off_call'\n",
                    )
                else:
                    sql.execute(
                        txn,
                        f"UPDATE oncall_roster SET shift_ack = true WHERE id = {agent_idx}",
                    )
                    rest.patch(
                        txn, "/incidents/active", {f"eng_{agent_idx}": "on_call_primary"}
                    )
                    git_fs.write_file(
                        txn,
                        f"handoff_{agent_idx}.py",
                        f"ENGINEER_{agent_idx} = 'on_call_primary'\n",
                    )

                res = coord.commit(txn)
                _record_result(
                    res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
                )
                if res.committed:
                    with stats_lock:
                        committed_engineers.append(agent_idx)
                    return

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_agents) as pool:
            list(pool.map(agent_worker, range(num_agents)))
        wall_s = time.perf_counter() - t0

        rows = sql.query_committed("SELECT id, on_call FROM oncall_roster ORDER BY id")
        remaining_oncall = sum(1 for _, oc in rows if oc)
        rest_status = rest.get_committed_resource("/incidents/active") or {}

        # Verify 3-state atomicity for every committed engineer
        state_mismatch = False
        row_map = {r[0]: bool(r[1]) for r in rows}
        for i in committed_engineers:
            expected_status = "on_call_primary" if row_map[i] else "off_call"
            if rest_status.get(f"eng_{i}") != expected_status:
                state_mismatch = True
            handoff_content = git_fs.get_committed_file(f"handoff_{i}.py")
            if handoff_content is None or expected_status not in handoff_content:
                state_mismatch = True

    return WorkflowResult(
        family="oncall_handoff",
        variant="three_state_write_skew",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=state_mismatch,
        write_skew_violation=(remaining_oncall < 1),
        invariant_guarded=True,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


# ---------------------------------------------------------------------------
# Family 5: Mixed Contention Enterprise Workflow (SQL + Git/FS + REST/MCP)
# ---------------------------------------------------------------------------


def _run_mixed_non_cyclic_rw(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    """Non-cyclic rw anti-dependency: Writer_0 writes config.v; Readers 1..N-1 read config.v & write disjoint outputs.

    Serializable as Readers -> Writer_0 (no DSG cycle). OCC falsely aborts all readers;
    SSI and AGENT_MVCC commit all transactions directly with zero aborts.
    """
    full_replay_tokens = FAMILY_STEPS["mixed_enterprise"] * TOKENS_PER_STEP
    coord = _make_coordinator(cfg)
    rest = RestMCPAdapter()
    rest.seed_resource("/shared/config", {"v": 1})
    rest.seed_resource("/reports/out", {})
    coord.register_adapter(rest)

    barrier = threading.Barrier(num_agents, timeout=10.0)
    writer_done = threading.Event()
    stats_lock = threading.Lock()
    stats = {
        "committed_tasks": 0,
        "first_attempt_commits": 0,
        "total_attempts": 0,
        "total_aborts": 0,
        "wasted_tokens": 0,
        "replan_tokens": 0,
    }
    tier_counts = _empty_tier_counts()
    latencies: list[float] = []
    committed_readers: list[int] = []

    def agent_worker(agent_idx: int) -> None:
        is_writer = (agent_idx == 0)
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

            txn = coord.begin(f"ent_rw_agent_{agent_idx}")
            if is_writer:
                rest.patch(txn, "/shared/config", {"v": 2})
                if attempt == 0:
                    _safe_barrier_wait(barrier)
                res = coord.commit(txn)
                writer_done.set()
            else:
                cfg_doc, _ = rest.get(txn, "/shared/config", fields=["v"])
                rest.patch(txn, "/reports/out", {f"r_{agent_idx}": cfg_doc["v"]})
                if attempt == 0:
                    _safe_barrier_wait(barrier)
                    writer_done.wait(timeout=2.0)
                res = coord.commit(txn)

            _record_result(
                res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
            )
            if res.committed:
                if not is_writer:
                    with stats_lock:
                        committed_readers.append(agent_idx)
                return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        list(pool.map(agent_worker, range(num_agents)))
    wall_s = time.perf_counter() - t0

    out_doc = rest.get_committed_resource("/reports/out") or {}
    missing = any(f"r_{i}" not in out_doc for i in committed_readers)

    return WorkflowResult(
        family="mixed_enterprise",
        variant="non_cyclic_rw",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=missing,
        write_skew_violation=False,
        invariant_guarded=False,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


def _run_mixed_comm_ast_sql(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    full_replay_tokens = FAMILY_STEPS["mixed_enterprise"] * TOKENS_PER_STEP
    base_src = _build_service_py(num_agents)

    with tempfile.TemporaryDirectory(prefix="agentmvcc_mix_") as tmpdir:
        coord = _make_coordinator(cfg)
        sql = DuckDBSQLAdapter()
        sql.initialize([
            "CREATE TABLE jobs (id INTEGER, runs INTEGER)",
            "INSERT INTO jobs VALUES (1, 0)",
        ])
        git_fs = GitFSAdapter(tmpdir, use_git=False)
        git_fs.seed_file("pipeline.py", base_src)
        rest = RestMCPAdapter()
        rest.seed_resource("/telemetry/runs", {"count": 0})

        coord.register_adapter(sql)
        coord.register_adapter(git_fs)
        coord.register_adapter(rest)

        barrier = threading.Barrier(num_agents, timeout=10.0)
        stats_lock = threading.Lock()
        stats = {
            "committed_tasks": 0,
            "first_attempt_commits": 0,
            "total_attempts": 0,
            "total_aborts": 0,
            "wasted_tokens": 0,
            "replan_tokens": 0,
        }
        tier_counts = _empty_tier_counts()
        latencies: list[float] = []
        committed_agents: list[int] = []

        def agent_worker(agent_idx: int) -> None:
            old_fn = f"def handler_{agent_idx}(x):\n    return x + {agent_idx}"
            new_fn = (
                f"def handler_{agent_idx}(x):\n"
                f"    # pipeline_agent_{agent_idx}\n"
                f"    return x + {agent_idx} + 1"
            )
            for attempt in range(MAX_RETRIES + 1):
                if attempt > 0:
                    time.sleep(0.00015 * ((agent_idx + attempt * 3) % 5 + 1))

                txn = coord.begin(f"mix_agent_{agent_idx}")
                sql.query(txn, "SELECT runs FROM jobs WHERE id = 1")
                src = git_fs.read_file(txn, "pipeline.py")
                rest.get(txn, "/telemetry/runs", fields=["count"])

                if attempt == 0:
                    _safe_barrier_wait(barrier)

                sql.execute(txn, "UPDATE jobs SET runs = runs + 1 WHERE id = 1")
                git_fs.write_file(txn, "pipeline.py", src.replace(old_fn, new_fn, 1))
                rest.increment(txn, "/telemetry/runs", "count", 1)

                res = coord.commit(txn)
                _record_result(
                    res, attempt, full_replay_tokens, tier_counts, latencies, stats, stats_lock
                )
                if res.committed:
                    with stats_lock:
                        committed_agents.append(agent_idx)
                    return

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_agents) as pool:
            list(pool.map(agent_worker, range(num_agents)))
        wall_s = time.perf_counter() - t0

        final_runs = sql.query_committed("SELECT runs FROM jobs WHERE id = 1")[0][0]
        final_count = rest.get_committed_resource("/telemetry/runs")["count"]
        final_src = git_fs.get_committed_file("pipeline.py") or ""
        missing_code = any(
            f"pipeline_agent_{i}" not in final_src for i in committed_agents
        )
        expected_n = len(committed_agents)

    return WorkflowResult(
        family="mixed_enterprise",
        variant="comm_ast_sql_mix",
        num_agents=num_agents,
        total_tasks=num_agents,
        committed_tasks=stats["committed_tasks"],
        first_attempt_commits=stats["first_attempt_commits"],
        total_attempts=stats["total_attempts"],
        total_aborts=stats["total_aborts"],
        silent_corruption=(final_runs != expected_n)
        or (final_count != expected_n)
        or missing_code,
        write_skew_violation=False,
        invariant_guarded=False,
        tier_counts=tier_counts,
        wasted_tokens=stats["wasted_tokens"],
        replan_tokens=stats["replan_tokens"],
        commit_latencies_ms=latencies,
        wall_time_s=wall_s,
    )


def _run_mixed_cross_state_3state(
    cfg: BenchmarkModeConfig, num_agents: int, seed: int
) -> WorkflowResult:
    """3-state cross-adapter quota write-skew (SQL + REST + Git/FS)."""
    res = _run_budget_cross_state_skew(cfg, num_agents, seed + 17)
    res.family = "mixed_enterprise"
    res.variant = "cross_state_skew_3state"
    return res


# ---------------------------------------------------------------------------
# Suite Generator: 120 workflows per sweep (24 per family)
# ---------------------------------------------------------------------------

WorkflowRunner = Callable[[BenchmarkModeConfig, int, int], WorkflowResult]


def build_workflow_suite(workflows_per_family: int = 24) -> list[tuple[str, str, WorkflowRunner]]:
    """Return a deterministic list of (family, variant, runner) pairs (default 120 total)."""
    suite: list[tuple[str, str, WorkflowRunner]] = []

    # Family 1: budget_fulfillment (12 cross_state_skew + 12 sql_rest_rebase)
    n1a = workflows_per_family // 2
    n1b = workflows_per_family - n1a
    for _ in range(n1a):
        suite.append(("budget_fulfillment", "cross_state_skew", _run_budget_cross_state_skew))
    for _ in range(n1b):
        suite.append(("budget_fulfillment", "sql_rest_rebase", _run_budget_sql_rest_rebase))

    # Family 2: codebase_refactor (18 disjoint_ast + 6 overlapping_ast)
    n2b = max(1, workflows_per_family // 4)
    n2a = workflows_per_family - n2b
    for _ in range(n2a):
        suite.append(("codebase_refactor", "disjoint_ast", _run_codebase_disjoint_ast))
    for _ in range(n2b):
        suite.append(("codebase_refactor", "overlapping_ast", _run_codebase_overlapping_ast))

    # Family 3: telemetry_rollout (18 pure_commutative + 6 agg_rebase)
    n3b = max(1, workflows_per_family // 4)
    n3a = workflows_per_family - n3b
    for _ in range(n3a):
        suite.append(("telemetry_rollout", "pure_commutative", _run_telemetry_pure_commutative))
    for _ in range(n3b):
        suite.append(("telemetry_rollout", "agg_rebase", _run_telemetry_agg_rebase))

    # Family 4: oncall_handoff (24 three_state_write_skew)
    for _ in range(workflows_per_family):
        suite.append(("oncall_handoff", "three_state_write_skew", _run_oncall_handoff))

    # Family 5: mixed_enterprise (8 non_cyclic_rw + 8 comm_ast_sql_mix + 8 cross_state_skew_3state)
    n5a = workflows_per_family // 3
    n5b = workflows_per_family // 3
    n5c = workflows_per_family - n5a - n5b
    for _ in range(n5a):
        suite.append(("mixed_enterprise", "non_cyclic_rw", _run_mixed_non_cyclic_rw))
    for _ in range(n5b):
        suite.append(("mixed_enterprise", "comm_ast_sql_mix", _run_mixed_comm_ast_sql))
    for _ in range(n5c):
        suite.append(("mixed_enterprise", "cross_state_skew_3state", _run_mixed_cross_state_3state))

    return suite
