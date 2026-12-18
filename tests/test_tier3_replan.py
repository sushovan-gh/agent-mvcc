"""Tests for Tier 3 minimal-context re-plan trigger and verified commit."""

from pathlib import Path

from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import (
    ConflictKind,
    IsolationMode,
    ResolutionTier,
    ResourceKey,
    SnapshotVersion,
    WriteOp,
    WriteOpKind,
)
from agent_mvcc.resolver.replan import MinimalReplanContext


BASE_PY = """def compute_tax(amount):
    return amount * 0.05


def unrelated_helper(x):
    return x + 1
"""

T1_PY = """def compute_tax(amount):
    return round(amount * 0.08, 2)


def unrelated_helper(x):
    return x + 1
"""

T2_PY = """def compute_tax(amount):
    return amount * 0.10


def unrelated_helper(x):
    return x + 1
"""


def test_tier3_minimal_replan_overlapping_python_function(tmp_path: Path):
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    fs = GitFSAdapter(tmp_path / "repo")
    fs.seed_file("tax.py", BASE_PY)
    coord.register_adapter(fs)

    captured_contexts: list[MinimalReplanContext] = []

    def replan_cb(ctx: MinimalReplanContext):
        captured_contexts.append(ctx)
        # Verify minimal context only contains changed symbol def:compute_tax (not unrelated_helper)
        changed = ctx.committed_deltas["git_fs"]["tax.py"]["changed_symbols"]
        assert "def:compute_tax" in changed
        assert "def:unrelated_helper" not in changed
        merged = """def compute_tax(amount):
    return round(amount * 0.09, 2)


def unrelated_helper(x):
    return x + 1
"""
        return [
            WriteOp(
                key=ResourceKey("git_fs", "tax.py", "def:compute_tax"),
                kind=WriteOpKind.AST_PATCH,
                payload={"rel_path": "tax.py", "new_content": merged},
                base_version=ctx.latest_version,
                metadata={"primary": True, "merged_content": merged},
            )
        ]

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2", replan_callback=replan_cb)

    fs.read_file(t1, "tax.py")
    fs.read_file(t2, "tax.py")
    fs.write_file(t1, "tax.py", T1_PY)
    fs.write_file(t2, "tax.py", T2_PY)

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert r2.committed
    assert r2.resolution_tier == ResolutionTier.TIER3_REPLAN
    assert len(captured_contexts) == 1
    assert r2.replan_tokens_used > 0
    assert r2.tokens_saved_estimate > 0
    assert "0.09" in fs.get_committed_file("tax.py")


def test_tier3_minimal_replan_resolves_cross_state_write_skew():
    """Cross-state SQL+REST budget cap <= 1000 resolved cleanly via Tier 3 minimal re-plan."""
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE ledger (id INTEGER, spent INTEGER)",
        "INSERT INTO ledger VALUES (1, 0)",
    ])
    rest = RestMCPAdapter()
    rest.seed_resource("/invoices/summary", {"spent": 0})
    coord.register_adapter(sql)
    coord.register_adapter(rest)
    coord.register_invariant(
        "budget_cap_1000",
        lambda adapters: (
            adapters["sql"].query_committed("SELECT spent FROM ledger WHERE id = 1")[0][0]
            + adapters["rest_mcp"].get_committed_resource("/invoices/summary")["spent"]
            <= 1000
        ),
    )

    def budget_replan(ctx: MinimalReplanContext):
        assert any(c.kind == ConflictKind.WRITE_SKEW for c in ctx.conflict_records)
        # Inspect ONLY the minimal delta from SQL ledger
        new_sql_spent = ctx.committed_deltas["sql"]["ledger"]["after"][0][1]
        remaining = 1000 - new_sql_spent
        adjusted_spend = min(600, remaining)
        return [
            WriteOp(
                key=ResourceKey("rest_mcp", "/invoices/summary", "spent"),
                kind=WriteOpKind.SET,
                payload={
                    "uri": "/invoices/summary",
                    "field_path": "spent",
                    "value": adjusted_spend,
                },
                base_version=ctx.latest_version,
            )
        ]

    t1 = coord.begin("sql_agent")
    t2 = coord.begin("rest_agent", replan_callback=budget_replan)

    sql.query(t1, "SELECT spent FROM ledger WHERE id = 1")
    rest.get(t1, "/invoices/summary", fields=["spent"])
    sql.query(t2, "SELECT spent FROM ledger WHERE id = 1")
    rest.get(t2, "/invoices/summary", fields=["spent"])

    sql.execute(t1, "UPDATE ledger SET spent = 600 WHERE id = 1")
    rest.patch(t2, "/invoices/summary", {"spent": 600})

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert r2.committed
    assert r2.resolution_tier == ResolutionTier.TIER3_REPLAN
    sql_spent = sql.query_committed("SELECT spent FROM ledger WHERE id = 1")[0][0]
    rest_spent = rest.get_committed_resource("/invoices/summary")["spent"]
    assert sql_spent == 600
    assert rest_spent == 400
    assert sql_spent + rest_spent == 1000


def test_tier3_replan_decline_aborts_cleanly(tmp_path: Path):
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    fs = GitFSAdapter(tmp_path / "repo")
    fs.seed_file("tax.py", BASE_PY)
    coord.register_adapter(fs)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2", replan_callback=lambda ctx: None)

    fs.read_file(t1, "tax.py")
    fs.read_file(t2, "tax.py")
    fs.write_file(t1, "tax.py", T1_PY)
    fs.write_file(t2, "tax.py", T2_PY)

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert not r2.committed
    assert r2.resolution_tier == ResolutionTier.ABORT
    assert "0.08" in fs.get_committed_file("tax.py")
