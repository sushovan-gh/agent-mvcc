"""Tests for Tier 2 deterministic AST rebase, SQL rebase, and 3-way JSON merge."""

import ast
from pathlib import Path

from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import IsolationMode, ResolutionTier


BASE_PY = """def compute_tax(amount):
    return amount * 0.05


def format_invoice(name, total):
    return f"{name}: {total}"
"""

T1_PY = """def compute_tax(amount):
    return round(amount * 0.08, 2)


def format_invoice(name, total):
    return f"{name}: {total}"
"""

T2_PY = """def compute_tax(amount):
    return amount * 0.05


def format_invoice(name, total):
    return f"INVOICE({name}) => ${total:.2f}"
"""


def test_tier2_python_ast_rebase_disjoint_functions(tmp_path: Path):
    # Under NO_CC, T2 silently clobbers T1's edit to compute_tax
    coord_nocc = TransactionCoordinator(mode=IsolationMode.NO_CC)
    fs_nocc = GitFSAdapter(tmp_path / "nocc")
    fs_nocc.seed_file("billing.py", BASE_PY)
    coord_nocc.register_adapter(fs_nocc)

    a1, a2 = coord_nocc.begin("a1"), coord_nocc.begin("a2")
    fs_nocc.read_file(a1, "billing.py")
    fs_nocc.read_file(a2, "billing.py")
    fs_nocc.write_file(a1, "billing.py", T1_PY)
    fs_nocc.write_file(a2, "billing.py", T2_PY)
    coord_nocc.commit(a1)
    coord_nocc.commit(a2)
    assert "0.08" not in fs_nocc.get_committed_file("billing.py")

    # Under AGENT_MVCC, both edits merge cleanly via Tier 2 AST rebase!
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    fs = GitFSAdapter(tmp_path / "mvcc")
    fs.seed_file("billing.py", BASE_PY)
    coord.register_adapter(fs)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")
    fs.read_file(t1, "billing.py")
    fs.read_file(t2, "billing.py")
    fs.write_file(t1, "billing.py", T1_PY)
    fs.write_file(t2, "billing.py", T2_PY)

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert r2.committed
    assert r2.resolution_tier == ResolutionTier.TIER2_REBASE
    merged = fs.get_committed_file("billing.py")
    assert "0.08" in merged
    assert "INVOICE(" in merged
    # Verify merged Python file parses cleanly
    ast.parse(merged)
    assert r2.replan_tokens_used == 0


def test_tier2_sql_deterministic_rebase_relative_update():
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE accounts (id INTEGER, balance INTEGER)",
        "INSERT INTO accounts VALUES (1, 100)",
    ])
    coord.register_adapter(sql)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")

    sql.query(t1, "SELECT balance FROM accounts WHERE id = 1")
    sql.query(t2, "SELECT balance FROM accounts WHERE id = 1")

    inv_sql = "SELECT balance FROM accounts WHERE id = 1"
    inv_check = lambda rows: rows[0][0] >= 0

    sql.execute(
        t1,
        "UPDATE accounts SET balance = balance - 30 WHERE id = 1",
        invariant_sql=inv_sql,
        invariant_check=inv_check,
    )
    sql.execute(
        t2,
        "UPDATE accounts SET balance = balance - 40 WHERE id = 1",
        invariant_sql=inv_sql,
        invariant_check=inv_check,
    )

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert r2.committed
    assert r2.resolution_tier == ResolutionTier.TIER2_REBASE
    assert r2.replan_tokens_used == 0
    assert sql.query_committed("SELECT balance FROM accounts WHERE id = 1")[0][0] == 30


def test_tier2_sql_rebase_rejects_invariant_violation():
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE accounts (id INTEGER, balance INTEGER)",
        "INSERT INTO accounts VALUES (1, 100)",
    ])
    coord.register_adapter(sql)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")
    sql.query(t1, "SELECT balance FROM accounts WHERE id = 1")
    sql.query(t2, "SELECT balance FROM accounts WHERE id = 1")

    inv_sql = "SELECT balance FROM accounts WHERE id = 1"
    inv_check = lambda rows: rows[0][0] >= 0

    sql.execute(
        t1,
        "UPDATE accounts SET balance = balance - 70 WHERE id = 1",
        invariant_sql=inv_sql,
        invariant_check=inv_check,
    )
    sql.execute(
        t2,
        "UPDATE accounts SET balance = balance - 50 WHERE id = 1",
        invariant_sql=inv_sql,
        invariant_check=inv_check,
    )

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert not r2.committed  # 30 - 50 = -20 violates balance >= 0!
    assert sql.query_committed("SELECT balance FROM accounts WHERE id = 1")[0][0] == 30


def test_tier2_json_3way_merge_disjoint_subtrees():
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    rest = RestMCPAdapter()
    rest.seed_resource(
        "/config/service",
        {"retries": {"max": 3}, "timeouts": {"read_ms": 500}},
    )
    coord.register_adapter(rest)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")
    d1, _ = rest.get(t1, "/config/service")
    d2, _ = rest.get(t2, "/config/service")

    d1["retries"]["max"] = 5
    d2["timeouts"]["read_ms"] = 1200

    rest.put(t1, "/config/service", d1)
    rest.put(t2, "/config/service", d2)

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert r2.committed
    assert r2.resolution_tier == ResolutionTier.TIER2_REBASE
    final_doc = rest.get_committed_resource("/config/service")
    assert final_doc == {"retries": {"max": 5}, "timeouts": {"read_ms": 1200}}
