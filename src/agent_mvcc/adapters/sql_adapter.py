"""DuckDB-backed SQL StateAdapter with automatic sqlglot read/write-set extraction."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import TYPE_CHECKING, Any, Callable, Optional

import duckdb
import sqlglot
from sqlglot import exp

from agent_mvcc.adapters.base import StateAdapter
from agent_mvcc.core.types import (
    ResourceKey,
    SnapshotVersion,
    TxnId,
    WriteOp,
    WriteOpKind,
)

if TYPE_CHECKING:
    from agent_mvcc.core.coordinator import Transaction


def extract_sql_read_write_keys(
    sql: str, adapter_name: str = "sql"
) -> tuple[list[ResourceKey], list[ResourceKey]]:
    """Parse a SQL statement with sqlglot and extract read and write ResourceKeys."""
    read_keys: list[ResourceKey] = []
    write_keys: list[ResourceKey] = []

    parsed = sqlglot.parse_one(sql, read="duckdb")
    where_node = parsed.find(exp.Where)
    where_sql = where_node.this.sql(dialect="duckdb") if where_node is not None else None

    if isinstance(parsed, exp.Select):
        tables = [t.name.lower() for t in parsed.find_all(exp.Table) if t.name]
        if not tables:
            tables = ["_anonymous"]
        has_star_or_agg = bool(
            list(parsed.find_all(exp.Star)) or list(parsed.find_all(exp.AggFunc))
        )
        proj_cols: list[Optional[str]] = []
        if has_star_or_agg:
            proj_cols = [None]
        else:
            cols = [c.name.lower() for c in parsed.find_all(exp.Column) if c.name]
            proj_cols = sorted(set(cols)) if cols else [None]
        for tbl in sorted(set(tables)):
            for col in proj_cols:
                read_keys.append(
                    ResourceKey(
                        adapter=adapter_name,
                        resource=tbl,
                        subkey=col,
                        predicate=where_sql,
                    )
                )

    elif isinstance(parsed, exp.Update):
        tbl_node = parsed.this
        tbl = tbl_node.name.lower() if isinstance(tbl_node, exp.Table) else str(tbl_node).lower()
        set_cols: list[str] = []
        rhs_cols: list[str] = []
        for eq in parsed.expressions:
            if isinstance(eq, exp.EQ):
                if isinstance(eq.this, exp.Column):
                    set_cols.append(eq.this.name.lower())
                for c in eq.expression.find_all(exp.Column):
                    rhs_cols.append(c.name.lower())
        if where_node is not None:
            for c in where_node.find_all(exp.Column):
                rhs_cols.append(c.name.lower())

        for col in sorted(set(rhs_cols)) or [None]:
            read_keys.append(
                ResourceKey(
                    adapter=adapter_name,
                    resource=tbl,
                    subkey=col,
                    predicate=where_sql,
                )
            )
        for col in sorted(set(set_cols)) or [None]:
            write_keys.append(
                ResourceKey(
                    adapter=adapter_name,
                    resource=tbl,
                    subkey=col,
                    predicate=where_sql,
                )
            )

    elif isinstance(parsed, exp.Insert):
        tbl_node = parsed.find(exp.Table)
        tbl = tbl_node.name.lower() if tbl_node is not None else "_anonymous"
        write_keys.append(
            ResourceKey(
                adapter=adapter_name,
                resource=tbl,
                subkey=None,
                predicate=None,
            )
        )
        # If INSERT ... SELECT, also record read tables
        for sel in parsed.find_all(exp.Select):
            r, _ = extract_sql_read_write_keys(sel.sql(dialect="duckdb"), adapter_name)
            read_keys.extend(r)

    elif isinstance(parsed, exp.Delete):
        tbl_node = parsed.find(exp.Table)
        tbl = tbl_node.name.lower() if tbl_node is not None else "_anonymous"
        read_keys.append(
            ResourceKey(adapter=adapter_name, resource=tbl, subkey=None, predicate=where_sql)
        )
        write_keys.append(
            ResourceKey(adapter=adapter_name, resource=tbl, subkey=None, predicate=where_sql)
        )

    else:
        tables = [t.name.lower() for t in parsed.find_all(exp.Table) if t.name]
        for tbl in sorted(set(tables)):
            read_keys.append(ResourceKey(adapter=adapter_name, resource=tbl))
            write_keys.append(ResourceKey(adapter=adapter_name, resource=tbl))

    return read_keys, write_keys


class DuckDBSQLAdapter(StateAdapter):
    """DuckDB SQL adapter providing MVCC snapshot isolation and deterministic rebase."""

    def __init__(self, name: str = "sql") -> None:
        self.name = name
        self.current_version: SnapshotVersion = SnapshotVersion(0)
        self._lock = threading.RLock()
        self._canonical = duckdb.connect(":memory:")
        self._table_ddls: dict[str, str] = {}
        self._table_cols: dict[str, list[str]] = {}
        self._snapshots: dict[SnapshotVersion, dict[str, list[tuple[Any, ...]]]] = {
            SnapshotVersion(0): {}
        }
        self._txn_conns: dict[TxnId, duckdb.DuckDBPyConnection] = {}
        self._conn_pool: list[duckdb.DuckDBPyConnection] = []
        self._staged_ops: dict[TxnId, list[WriteOp]] = {}

    def initialize(self, statements: list[str]) -> None:
        """Create initial tables and seed data at version 0."""
        with self._lock:
            for stmt in statements:
                self._canonical.execute(stmt)
                parsed = sqlglot.parse_one(stmt, read="duckdb")
                if isinstance(parsed, exp.Create):
                    tbl = parsed.find(exp.Table)
                    if tbl is not None and tbl.name:
                        tname = tbl.name.lower()
                        self._table_ddls[tname] = stmt
            self._refresh_table_metadata()
            self._snapshots[self.current_version] = self._capture_snapshot(self._canonical)

    def _refresh_table_metadata(self) -> None:
        rows = self._canonical.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
        for (tname,) in rows:
            tname_l = tname.lower()
            cols = [
                r[0]
                for r in self._canonical.execute(
                    f"SELECT column_name FROM information_schema.columns "
                    f"WHERE table_schema = 'main' AND lower(table_name) = '{tname_l}' "
                    f"ORDER BY ordinal_position"
                ).fetchall()
            ]
            self._table_cols[tname_l] = cols

    def _capture_snapshot(
        self, conn: duckdb.DuckDBPyConnection
    ) -> dict[str, list[tuple[Any, ...]]]:
        snap: dict[str, list[tuple[Any, ...]]] = {}
        for tname in sorted(self._table_ddls.keys()):
            rows = conn.execute(f"SELECT * FROM {tname}").fetchall()
            snap[tname] = [tuple(r) for r in rows]
        return snap

    def _hydrate_conn(self, version: SnapshotVersion) -> duckdb.DuckDBPyConnection:
        reused = bool(self._conn_pool)
        conn = self._conn_pool.pop() if reused else duckdb.connect(":memory:")
        snap = self._snapshots.get(version, self._snapshots[self.current_version])
        for tname, ddl in self._table_ddls.items():
            if reused:
                conn.execute(f"DELETE FROM {tname}")
            else:
                conn.execute(ddl)
            rows = snap.get(tname, [])
            if rows:
                placeholders = ", ".join(["?"] * len(rows[0]))
                conn.executemany(
                    f"INSERT INTO {tname} VALUES ({placeholders})", rows
                )
        return conn

    def begin_txn(self, txn_id: TxnId, snapshot_version: SnapshotVersion) -> None:
        with self._lock:
            self._txn_conns[txn_id] = self._hydrate_conn(snapshot_version)
            self._staged_ops[txn_id] = []

    def query(
        self,
        txn: Transaction,
        sql: str,
        params: Optional[list[Any]] = None,
    ) -> list[tuple[Any, ...]]:
        """Execute a read-only SQL query on the transaction's snapshot and record ReadSet."""
        read_keys, _ = extract_sql_read_write_keys(sql, self.name)
        conn = self._txn_conns[txn.txn_id]
        rows = conn.execute(sql, params or []).fetchall()
        digest = hashlib.sha256(
            json.dumps(rows, default=str).encode("utf-8")
        ).hexdigest()[:16]
        for key in read_keys:
            txn.read_set.add(key, txn.start_ts, value_digest=digest)
        return rows

    def execute(
        self,
        txn: Transaction,
        sql: str,
        params: Optional[list[Any]] = None,
        invariant_sql: Optional[str] = None,
        invariant_check: Optional[Callable[[list[tuple[Any, ...]]], bool]] = None,
    ) -> None:
        """Execute a mutating SQL statement inside the txn snapshot and stage WriteOps."""
        read_keys, write_keys = extract_sql_read_write_keys(sql, self.name)
        conn = self._txn_conns[txn.txn_id]
        conn.execute(sql, params or [])
        for key in read_keys:
            txn.read_set.add(key, txn.start_ts)
        primary_key = write_keys[0] if write_keys else ResourceKey(self.name, "_sql")
        op = WriteOp(
            key=primary_key,
            kind=WriteOpKind.SQL_STMT,
            payload={"sql": sql, "params": list(params) if params else []},
            base_version=txn.start_ts,
            metadata={
                "all_write_keys": write_keys,
                "invariant_sql": invariant_sql,
                "invariant_check": invariant_check,
            },
        )
        txn.write_set.add(op)
        self.stage_write(txn.txn_id, op)
        # Also register any additional column write keys for fine-grained overlap detection
        for extra_key in write_keys[1:]:
            txn.write_set.add(
                WriteOp(
                    key=extra_key,
                    kind=WriteOpKind.SQL_STMT,
                    payload={"sql": sql, "params": list(params) if params else [], "shadow": True},
                    base_version=txn.start_ts,
                    metadata={"shadow": True},
                )
            )

    def stage_write(self, txn_id: TxnId, op: WriteOp) -> None:
        with self._lock:
            self._staged_ops.setdefault(txn_id, []).append(op)

    def simulate_ops_on_latest(
        self, ops: list[WriteOp]
    ) -> tuple[bool, Optional[str]]:
        """Test executing SQL WriteOps against the latest committed state using a rollback txn."""
        with self._lock:
            self._canonical.execute("BEGIN TRANSACTION")
            try:
                for op in ops:
                    if op.metadata.get("shadow"):
                        continue
                    if op.kind == WriteOpKind.SQL_STMT:
                        self._canonical.execute(op.payload["sql"], op.payload.get("params", []))
                        inv_sql = op.metadata.get("invariant_sql")
                        inv_fn = op.metadata.get("invariant_check")
                        if inv_sql and inv_fn is not None:
                            res = self._canonical.execute(inv_sql).fetchall()
                            if not inv_fn(res):
                                return False, f"SQL invariant failed after rebase: {inv_sql}"
                return True, None
            except Exception as exc:
                return False, str(exc)
            finally:
                self._canonical.execute("ROLLBACK")

    def get_committed_delta(
        self, since_version: SnapshotVersion, keys: list[ResourceKey]
    ) -> dict[str, Any]:
        with self._lock:
            old_snap = self._snapshots.get(since_version, {})
            new_snap = self._snapshots.get(self.current_version, {})
            tables = sorted({k.resource for k in keys if k.adapter == self.name})
            delta: dict[str, Any] = {}
            for tbl in tables:
                old_rows = old_snap.get(tbl, [])
                new_rows = new_snap.get(tbl, [])
                if old_rows != new_rows:
                    delta[tbl] = {
                        "columns": self._table_cols.get(tbl, []),
                        "before": old_rows,
                        "after": new_rows,
                    }
            return delta

    def validate_and_apply(
        self,
        txn_id: TxnId,
        ops: list[WriteOp],
        commit_version: SnapshotVersion,
    ) -> None:
        with self._lock:
            self._canonical.execute("BEGIN TRANSACTION")
            try:
                for op in ops:
                    if op.metadata.get("shadow"):
                        continue
                    if op.kind == WriteOpKind.SQL_STMT:
                        self._canonical.execute(
                            op.payload["sql"], op.payload.get("params", [])
                        )
                        inv_sql = op.metadata.get("invariant_sql")
                        inv_fn = op.metadata.get("invariant_check")
                        if inv_sql and inv_fn is not None:
                            res = self._canonical.execute(inv_sql).fetchall()
                            if not inv_fn(res):
                                raise RuntimeError(f"SQL invariant failed: {inv_sql}")
                self._canonical.execute("COMMIT")
            except Exception as exc:
                self._canonical.execute("ROLLBACK")
                raise RuntimeError(f"SQL validation failed: {exc}") from exc
            self.current_version = commit_version
            self._snapshots[commit_version] = self._capture_snapshot(self._canonical)
            self._cleanup_txn(txn_id)

    def rollback(self, txn_id: TxnId) -> None:
        with self._lock:
            self._cleanup_txn(txn_id)

    def _cleanup_txn(self, txn_id: TxnId) -> None:
        conn = self._txn_conns.pop(txn_id, None)
        if conn is not None:
            if len(self._conn_pool) < 32 and self._table_ddls:
                self._conn_pool.append(conn)
            else:
                conn.close()
        self._staged_ops.pop(txn_id, None)

    def restore_version(self, version: SnapshotVersion) -> None:
        with self._lock:
            candidates = [v for v in self._snapshots if v <= version]
            if not candidates:
                return
            target = max(candidates)
            for v in [k for k in self._snapshots if k > target]:
                del self._snapshots[v]
            self.current_version = target
            self._canonical.close()
            self._canonical = self._hydrate_conn(target)

    def query_committed(
        self, sql: str, params: Optional[list[Any]] = None
    ) -> list[tuple[Any, ...]]:
        """Read-only inspection of the latest committed state (for tests/invariants)."""
        with self._lock:
            return self._canonical.execute(sql, params or []).fetchall()

    def current_state_hash(self) -> str:
        with self._lock:
            snap = self._snapshots.get(self.current_version, {})
            serialized = json.dumps(
                {k: sorted(snap[k], key=str) for k in sorted(snap.keys())},
                default=str,
            )
            return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
