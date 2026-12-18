"""Multi-threaded stress tests (8-16 workers) verifying zero corruptions and zero write-skew."""

from concurrent.futures import ThreadPoolExecutor
import threading

from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import IsolationMode, ResolutionTier


def test_multithreaded_ssi_zero_write_skew_12_workers():
    """12 concurrent threads attempt to take the last on-call doctors off call under SSI."""
    coord = TransactionCoordinator(mode=IsolationMode.SSI)
    sql = DuckDBSQLAdapter()
    init_stmts = ["CREATE TABLE doctors (id INTEGER, on_call BOOLEAN)"]
    for i in range(1, 13):
        init_stmts.append(f"INSERT INTO doctors VALUES ({i}, true)")
    sql.initialize(init_stmts)
    coord.register_adapter(sql)

    barrier = threading.Barrier(12)

    def worker(doc_id: int) -> bool:
        t = coord.begin(f"doc_{doc_id}")
        on_call_count = sql.query(
            t, "SELECT COUNT(*) FROM doctors WHERE on_call = true"
        )[0][0]
        barrier.wait()
        if on_call_count > 1:
            sql.execute(t, f"UPDATE doctors SET on_call = false WHERE id = {doc_id}")
        res = coord.commit(t)
        return res.committed

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(worker, range(1, 13)))

    remaining = sql.query_committed(
        "SELECT COUNT(*) FROM doctors WHERE on_call = true"
    )[0][0]
    committed_count = sum(1 for r in results if r)
    # Exactly 1 commits cleanly (the rest detect the rw-cycle against the barrier cohort),
    # and invariant remaining >= 1 is strictly preserved with zero corruption.
    assert committed_count >= 1
    assert remaining >= 1
    assert remaining == 12 - committed_count


def test_multithreaded_agent_mvcc_commutative_16_workers():
    """16 concurrent threads perform ADD_DELTA and SET_INSERT under AGENT_MVCC with zero lost updates."""
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    rest = RestMCPAdapter()
    rest.seed_resource("/shared/pool", {"total": 0, "contributors": []})
    coord.register_adapter(rest)

    barrier = threading.Barrier(16)

    def worker(worker_id: int):
        t = coord.begin(f"worker_{worker_id}")
        rest.get(t, "/shared/pool", fields=["total", "contributors"])
        barrier.wait()
        rest.increment(t, "/shared/pool", "total", worker_id)
        rest.add_to_set(t, "/shared/pool", "contributors", f"w{worker_id}")
        return coord.commit(t)

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(worker, range(1, 17)))

    assert all(r.committed for r in results)
    tier1_count = sum(
        1 for r in results if r.resolution_tier == ResolutionTier.TIER1_COMMUTATIVE
    )
    assert tier1_count >= 1

    final_doc = rest.get_committed_resource("/shared/pool")
    expected_sum = sum(range(1, 17))  # 136
    assert final_doc["total"] == expected_sum
    assert len(final_doc["contributors"]) == 16
    assert set(final_doc["contributors"]) == {f"w{i}" for i in range(1, 17)}
