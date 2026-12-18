"""Tests for Write-Skew anomalies (SQL on-call, cross-state budget cap, 3-txn cycle, SSI vs OCC)."""

from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import ConflictKind, IsolationMode


def _run_on_call_write_skew(mode: IsolationMode):
    """Classic Fekete/Cahill on-call doctors anomaly: at least 1 doctor must remain on call."""
    coord = TransactionCoordinator(mode=mode)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE doctors (id INTEGER, name VARCHAR, on_call BOOLEAN)",
        "INSERT INTO doctors VALUES (1, 'Alice', true)",
        "INSERT INTO doctors VALUES (2, 'Bob', true)",
    ])
    coord.register_adapter(sql)

    t1 = coord.begin("doctor_alice")
    t2 = coord.begin("doctor_bob")

    # Both query count of on-call doctors and see 2 -> each thinks it's safe to go off call
    c1 = sql.query(t1, "SELECT COUNT(*) FROM doctors WHERE on_call = true")[0][0]
    c2 = sql.query(t2, "SELECT COUNT(*) FROM doctors WHERE on_call = true")[0][0]
    assert c1 == 2 and c2 == 2

    # Disjoint row updates (id = 1 vs id = 2) -> no write-write conflict!
    sql.execute(t1, "UPDATE doctors SET on_call = false WHERE id = 1")
    sql.execute(t2, "UPDATE doctors SET on_call = false WHERE id = 2")

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)
    remaining = sql.query_committed("SELECT COUNT(*) FROM doctors WHERE on_call = true")[0][0]
    return r1, r2, remaining


def test_sql_on_call_write_skew():
    # NO_CC and SI (write-write FCW only) BOTH miss write skew -> 0 doctors on call!
    for mode in (IsolationMode.NO_CC, IsolationMode.SI):
        r1, r2, remaining = _run_on_call_write_skew(mode)
        assert r1.committed and r2.committed
        assert remaining == 0  # Invariant violated!

    # SSI and AGENT_MVCC detect the rw-antidependency cycle and keep >= 1 doctor on call
    for mode in (IsolationMode.SSI, IsolationMode.AGENT_MVCC):
        r1, r2, remaining = _run_on_call_write_skew(mode)
        assert r1.committed
        assert not r2.committed
        assert any(c.kind == ConflictKind.WRITE_SKEW for c in r2.conflicts_detected)
        assert remaining == 1


def _run_cross_state_budget_write_skew(mode: IsolationMode):
    """Cross-state invariant: SQL ledger spend + REST invoice spend must stay <= 1000."""
    coord = TransactionCoordinator(mode=mode)
    sql = DuckDBSQLAdapter()
    sql.initialize([
        "CREATE TABLE ledger (id INTEGER, spent INTEGER)",
        "INSERT INTO ledger VALUES (1, 0)",
    ])
    rest = RestMCPAdapter()
    rest.seed_resource("/invoices/summary", {"spent": 0})
    coord.register_adapter(sql)
    coord.register_adapter(rest)

    t1 = coord.begin("sql_spender")
    t2 = coord.begin("rest_spender")

    # Both read BOTH stores to check total spend <= 1000
    s1_sql = sql.query(t1, "SELECT spent FROM ledger WHERE id = 1")[0][0]
    s1_rest = rest.get(t1, "/invoices/summary", fields=["spent"])[0]["spent"]
    assert s1_sql + s1_rest == 0

    s2_sql = sql.query(t2, "SELECT spent FROM ledger WHERE id = 1")[0][0]
    s2_rest = rest.get(t2, "/invoices/summary", fields=["spent"])[0]["spent"]
    assert s2_sql + s2_rest == 0

    # T1 spends 600 in SQL; T2 spends 600 in REST (completely disjoint write sets!)
    sql.execute(t1, "UPDATE ledger SET spent = 600 WHERE id = 1")
    rest.patch(t2, "/invoices/summary", {"spent": 600})

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)
    total = (
        sql.query_committed("SELECT spent FROM ledger WHERE id = 1")[0][0]
        + rest.get_committed_resource("/invoices/summary")["spent"]
    )
    return r1, r2, total


def test_cross_state_sql_rest_write_skew():
    for mode in (IsolationMode.NO_CC, IsolationMode.SI):
        r1, r2, total = _run_cross_state_budget_write_skew(mode)
        assert r1.committed and r2.committed
        assert total == 1200  # Exceeded 1000 cap!

    for mode in (IsolationMode.SSI, IsolationMode.AGENT_MVCC):
        r1, r2, total = _run_cross_state_budget_write_skew(mode)
        assert r1.committed
        assert not r2.committed
        assert any(c.kind == ConflictKind.WRITE_SKEW for c in r2.conflicts_detected)
        assert total == 600


def test_ssi_allows_non_cyclic_rw_that_occ_falsely_aborts():
    """T1 reads A and writes B; T2 only writes A. Serializable as T1 -> T2 (no cycle)."""
    def run(mode: IsolationMode):
        coord = TransactionCoordinator(mode=mode)
        rest = RestMCPAdapter()
        rest.seed_resource("/doc", {"a": 1, "b": 2})
        coord.register_adapter(rest)

        t1 = coord.begin("agent_1")
        t2 = coord.begin("agent_2")

        rest.get(t1, "/doc", fields=["a"])
        rest.patch(t1, "/doc", {"b": 20})

        rest.patch(t2, "/doc", {"a": 10})

        # T2 commits first; then T1 tries to commit.
        # Edge is T1 --rw--> T2 only (no reverse edge, no cycle).
        r2 = coord.commit(t2)
        r1 = coord.commit(t1)
        return r2, r1

    # OCC aborts T1 unnecessarily on a non-cyclic rw edge
    r2_occ, r1_occ = run(IsolationMode.OCC)
    assert r2_occ.committed and not r1_occ.committed

    # SSI recognizes the schedule is serializable (T1 -> T2) and commits both!
    r2_ssi, r1_ssi = run(IsolationMode.SSI)
    assert r2_ssi.committed and r1_ssi.committed


def test_three_transaction_write_skew_cycle():
    """3-transaction cycle: T1 reads A writes B, T2 reads B writes C, T3 reads C writes A."""
    coord = TransactionCoordinator(mode=IsolationMode.SSI)
    rest = RestMCPAdapter()
    rest.seed_resource("/ring", {"a": 1, "b": 1, "c": 1})
    coord.register_adapter(rest)

    t1 = coord.begin("t1")
    t2 = coord.begin("t2")
    t3 = coord.begin("t3")

    rest.get(t1, "/ring", fields=["a"])
    rest.patch(t1, "/ring", {"b": 2})

    rest.get(t2, "/ring", fields=["b"])
    rest.patch(t2, "/ring", {"c": 2})

    rest.get(t3, "/ring", fields=["c"])
    rest.patch(t3, "/ring", {"a": 2})

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)
    r3 = coord.commit(t3)

    assert r1.committed
    # By the time T3 commits (or T2 if Cahill dangerous structure fires), cycle is blocked
    assert not (r1.committed and r2.committed and r3.committed)
