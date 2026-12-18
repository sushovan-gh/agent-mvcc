"""Tests for atomic cross-state transactions spanning SQL + Git/FS + REST/MCP."""

from pathlib import Path
import subprocess

from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import IsolationMode


def test_cross_state_atomic_commit_with_git(tmp_path: Path):
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE releases (version VARCHAR, status VARCHAR)",
    ])
    fs = GitFSAdapter(tmp_path / "repo", use_git=True)
    fs.seed_file("CHANGELOG.md", "# Changelog\n")
    rest = RestMCPAdapter()
    rest.seed_resource("/deploy/prod", {"version": "v0.0.0"})

    coord.register_adapter(sql)
    coord.register_adapter(fs)
    coord.register_adapter(rest)

    t = coord.begin("release_agent")
    sql.execute(t, "INSERT INTO releases VALUES ('v1.0.0', 'deployed')")
    fs.write_file(t, "CHANGELOG.md", "# Changelog\n- v1.0.0 released\n")
    rest.patch(t, "/deploy/prod", {"version": "v1.0.0"})

    res = coord.commit(t)
    assert res.committed
    assert sql.query_committed("SELECT version, status FROM releases") == [("v1.0.0", "deployed")]
    assert "v1.0.0 released" in fs.get_committed_file("CHANGELOG.md")
    assert rest.get_committed_resource("/deploy/prod")["version"] == "v1.0.0"

    # Verify real Git commit was created
    log = subprocess.run(
        ["git", "log", "--oneline"],
        cwd=tmp_path / "repo",
        check=True,
        capture_output=True,
        text=True,
    )
    assert f"txn {t.txn_id}" in log.stdout


def test_cross_state_atomic_rollback_on_invariant_failure(tmp_path: Path):
    coord = TransactionCoordinator(mode=IsolationMode.SSI)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE budget (id INTEGER, amount INTEGER)",
        "INSERT INTO budget VALUES (1, 500)",
    ])
    fs = GitFSAdapter(tmp_path / "repo")
    fs.seed_file("status.txt", "clean")
    rest = RestMCPAdapter()
    rest.seed_resource("/budget/api", {"amount": 500})

    compensated = []
    rest.register_compensation("/budget/api", lambda tid, uri: compensated.append((tid, uri)))

    # Global cross-state invariant: SQL and REST budgets must always match
    coord.register_invariant(
        "sql_rest_budget_parity",
        lambda adapters: (
            adapters["sql"].query_committed("SELECT amount FROM budget WHERE id = 1")[0][0]
            == adapters["rest_mcp"].get_committed_resource("/budget/api")["amount"]
        ),
    )
    coord.register_adapter(sql)
    coord.register_adapter(fs)
    coord.register_adapter(rest)

    sql_hash_before = sql.current_state_hash()
    fs_hash_before = fs.current_state_hash()
    rest_hash_before = rest.current_state_hash()

    t = coord.begin("mismatched_agent")
    sql.execute(t, "UPDATE budget SET amount = 300 WHERE id = 1")
    fs.write_file(t, "status.txt", "dirty")
    rest.patch(t, "/budget/api", {"amount": 400})  # Mismatch -> violates parity invariant!

    res = coord.commit(t)
    assert not res.committed
    # All three adapters must be completely untouched (exact state hashes preserved)
    assert sql.current_state_hash() == sql_hash_before
    assert fs.current_state_hash() == fs_hash_before
    assert rest.current_state_hash() == rest_hash_before
    assert len(compensated) == 1
