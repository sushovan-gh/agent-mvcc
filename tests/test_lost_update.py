"""Tests for classic Lost Update anomaly across SQL, Git/FS, and REST/MCP."""

from pathlib import Path

from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import ConflictKind, IsolationMode, ResolutionTier


def _run_sql_lost_update(mode: IsolationMode):
    coord = TransactionCoordinator(mode=mode)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE accounts (id INTEGER, balance INTEGER)",
        "INSERT INTO accounts VALUES (1, 100)",
    ])
    coord.register_adapter(sql)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")

    b1 = sql.query(t1, "SELECT balance FROM accounts WHERE id = 1")[0][0]
    b2 = sql.query(t2, "SELECT balance FROM accounts WHERE id = 1")[0][0]
    assert b1 == 100 and b2 == 100

    # Both write hardcoded stale computations (classic lost update)
    sql.execute(t1, f"UPDATE accounts SET balance = {b1 - 30} WHERE id = 1")
    sql.execute(t2, f"UPDATE accounts SET balance = {b2 - 40} WHERE id = 1")

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)
    final_balance = sql.query_committed("SELECT balance FROM accounts WHERE id = 1")[0][0]
    return r1, r2, final_balance


def test_sql_lost_update_across_modes():
    # NO_CC silently loses T1's -30 update (balance becomes 60 instead of 70 or 30)
    r1, r2, bal_nocc = _run_sql_lost_update(IsolationMode.NO_CC)
    assert r1.committed and r2.committed
    assert bal_nocc == 60

    # OCC, SSI, and AGENT_MVCC (without replan callback) catch the lost update
    for mode in (IsolationMode.OCC, IsolationMode.SSI, IsolationMode.AGENT_MVCC):
        r1, r2, bal = _run_sql_lost_update(mode)
        assert r1.committed
        assert not r2.committed
        assert r2.resolution_tier == ResolutionTier.ABORT
        assert any(c.kind == ConflictKind.LOST_UPDATE for c in r2.conflicts_detected)
        assert bal == 70


def test_git_fs_lost_update_across_modes(tmp_path: Path):
    def run(mode: IsolationMode):
        d = tmp_path / mode.value
        coord = TransactionCoordinator(mode=mode)
        fs = GitFSAdapter(d)
        fs.seed_file("notes.txt", "v0\n")
        coord.register_adapter(fs)

        t1 = coord.begin("agent_1")
        t2 = coord.begin("agent_2")
        c1 = fs.read_file(t1, "notes.txt")
        c2 = fs.read_file(t2, "notes.txt")

        fs.write_file(t1, "notes.txt", c1 + "edit_from_t1\n")
        fs.write_file(t2, "notes.txt", c2 + "edit_from_t2\n")

        r1 = coord.commit(t1)
        r2 = coord.commit(t2)
        return r1, r2, fs.get_committed_file("notes.txt")

    r1, r2, final_nocc = run(IsolationMode.NO_CC)
    assert r1.committed and r2.committed
    assert "edit_from_t1" not in final_nocc
    assert "edit_from_t2" in final_nocc

    for mode in (IsolationMode.OCC, IsolationMode.SSI, IsolationMode.AGENT_MVCC):
        r1, r2, final_text = run(mode)
        assert r1.committed and not r2.committed
        assert "edit_from_t1" in final_text
        assert "edit_from_t2" not in final_text


def test_rest_mcp_lost_update_across_modes():
    def run(mode: IsolationMode):
        coord = TransactionCoordinator(mode=mode)
        rest = RestMCPAdapter()
        rest.seed_resource("/tickets/42", {"status": "open", "owner": "unassigned"})
        coord.register_adapter(rest)

        t1 = coord.begin("agent_1")
        t2 = coord.begin("agent_2")
        rest.get(t1, "/tickets/42", fields=["owner"])
        rest.get(t2, "/tickets/42", fields=["owner"])

        rest.patch(t1, "/tickets/42", {"owner": "alice"})
        rest.patch(t2, "/tickets/42", {"owner": "bob"})

        r1 = coord.commit(t1)
        r2 = coord.commit(t2)
        return r1, r2, rest.get_committed_resource("/tickets/42")

    r1, r2, doc_nocc = run(IsolationMode.NO_CC)
    assert r1.committed and r2.committed
    assert doc_nocc["owner"] == "bob"  # T1's assignment was silently overwritten

    for mode in (IsolationMode.OCC, IsolationMode.SSI, IsolationMode.AGENT_MVCC):
        r1, r2, doc = run(mode)
        assert r1.committed and not r2.committed
        assert doc["owner"] == "alice"
