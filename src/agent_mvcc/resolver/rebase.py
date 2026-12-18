"""Tier 2 Resolver: Deterministic AST, SQL, and structural JSON 3-way rebase."""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from typing import Any, Optional

import sqlglot
from sqlglot import exp

from agent_mvcc.adapters.base import StateAdapter
from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter, extract_python_symbols
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.resolver.commutativity import _is_true_multi_object_write_skew
from agent_mvcc.core.types import (
    ConflictKind,
    ConflictRecord,
    SnapshotVersion,
    WriteOp,
    WriteOpKind,
)


@dataclass
class Tier2Result:
    """Outcome of Tier 2 deterministic rebase."""

    resolved: bool
    rebased_ops: list[WriteOp] = field(default_factory=list)
    reason: str = ""


def merge_python_ast(
    base_src: str, committed_src: str, proposed_src: str
) -> tuple[bool, Optional[str], str]:
    """Perform deterministic top-level Python AST 3-way merge.

    Succeeds if committed and proposed edits modify disjoint top-level symbols
    (functions, classes, imports, assignments) and the merged output parses cleanly.
    """
    try:
        base_syms = extract_python_symbols(base_src) if base_src.strip() else {}
        comm_syms = extract_python_symbols(committed_src) if committed_src.strip() else {}
        prop_syms = extract_python_symbols(proposed_src) if proposed_src.strip() else {}
    except SyntaxError as exc:
        return False, None, f"AST parse error: {exc}"

    all_keys = list(dict.fromkeys([*base_syms.keys(), *comm_syms.keys(), *prop_syms.keys()]))
    merged_segments: list[str] = []
    overlapping: list[str] = []

    for sym in all_keys:
        b = base_syms.get(sym)
        c = comm_syms.get(sym)
        p = prop_syms.get(sym)

        if c == p:
            if c is not None:
                merged_segments.append(c)
        elif c == b:
            if p is not None:
                merged_segments.append(p)
        elif p == b:
            if c is not None:
                merged_segments.append(c)
        else:
            overlapping.append(sym)

    if overlapping:
        return (
            False,
            None,
            f"Overlapping AST symbol edits: {', '.join(overlapping)}",
        )

    merged_src = "\n\n".join(seg.rstrip("\n") for seg in merged_segments) + "\n"
    try:
        ast.parse(merged_src)
    except SyntaxError as exc:
        return False, None, f"Merged AST failed syntax check: {exc}"

    return True, merged_src, "Deterministic Python AST 3-way merge succeeded"


def merge_json_3way(
    base_doc: dict[str, Any],
    committed_doc: dict[str, Any],
    proposed_doc: dict[str, Any],
    path: str = "",
) -> tuple[bool, Optional[dict[str, Any]], str]:
    """Perform deterministic recursive 3-way merge on JSON objects."""
    merged: dict[str, Any] = {}
    all_keys = sorted(
        set(base_doc.keys()) | set(committed_doc.keys()) | set(proposed_doc.keys())
    )
    _MISSING = object()

    for k in all_keys:
        full_path = f"{path}.{k}" if path else k
        b = base_doc.get(k, _MISSING)
        c = committed_doc.get(k, _MISSING)
        p = proposed_doc.get(k, _MISSING)

        if c == p:
            if c is not _MISSING:
                merged[k] = copy.deepcopy(c)
        elif c == b:
            if p is not _MISSING:
                merged[k] = copy.deepcopy(p)
        elif p == b:
            if c is not _MISSING:
                merged[k] = copy.deepcopy(c)
        elif isinstance(c, dict) and isinstance(p, dict):
            b_dict = b if isinstance(b, dict) else {}
            ok, sub_merged, reason = merge_json_3way(b_dict, c, p, full_path)
            if not ok or sub_merged is None:
                return False, None, reason
            merged[k] = sub_merged
        else:
            return False, None, f"Overlapping JSON field conflict at '{full_path}'"

    return True, merged, "Deterministic JSON 3-way merge succeeded"


def _is_relative_or_disjoint_sql(
    sql: str, conflicting_cols: set[Optional[str]]
) -> bool:
    """Verify whether a SQL statement can be safely re-evaluated on a newer snapshot.

    - INSERT statements without conflicting keys are rebasable (subject to DB/invariant checks).
    - UPDATE statements are rebasable if every SET target column that overlaps a
      concurrent write is updated via a relative self-referencing expression
      (e.g., balance = balance - 40), rather than overwriting with a stale literal.
    """
    parsed = sqlglot.parse_one(sql, read="duckdb")
    if isinstance(parsed, exp.Insert):
        return True
    if isinstance(parsed, exp.Update):
        for eq in parsed.expressions:
            if isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column):
                col = eq.this.name.lower()
                if col in conflicting_cols or None in conflicting_cols:
                    rhs_cols = {c.name.lower() for c in eq.expression.find_all(exp.Column)}
                    if col not in rhs_cols:
                        return False
        return True
    return False


class DeterministicRebaser:
    """Tier 2 conflict resolver performing AST, SQL, and JSON deterministic rebase."""

    def try_resolve(
        self,
        txn_ops: list[WriteOp],
        concurrent_committed_ops: list[WriteOp],
        conflicts: list[ConflictRecord],
        adapters: dict[str, StateAdapter],
        start_ts: SnapshotVersion,
    ) -> Tier2Result:
        if not txn_ops:
            return Tier2Result(resolved=True, rebased_ops=[], reason="No writes to rebase")

        # True multi-object/cross-row write-skew cycles violate global invariants and must escalate to Tier 3.
        if _is_true_multi_object_write_skew(txn_ops, concurrent_committed_ops, conflicts):
            return Tier2Result(
                resolved=False,
                reason="Write-skew cycle cannot be deterministically rebased without re-planning",
            )

        rebased_ops: list[WriteOp] = []
        handled_ast_files: set[tuple[str, str]] = set()
        sql_ops_by_adapter: dict[str, list[WriteOp]] = {}

        for op in txn_ops:
            adapter = adapters.get(op.key.adapter)
            if adapter is None:
                return Tier2Result(
                    resolved=False, reason=f"Unknown adapter '{op.key.adapter}'"
                )

            if op.kind == WriteOpKind.AST_PATCH and isinstance(adapter, GitFSAdapter):
                file_key = (adapter.name, op.key.resource)
                if file_key in handled_ast_files:
                    continue
                handled_ast_files.add(file_key)
                base_src = op.payload.get("base_content", "")
                committed_src = adapter.get_committed_file(op.key.resource) or ""
                proposed_src = op.payload.get("new_content", "")
                ok, merged_src, reason = merge_python_ast(
                    base_src, committed_src, proposed_src
                )
                if not ok or merged_src is None:
                    return Tier2Result(resolved=False, reason=reason)
                new_op = copy.deepcopy(op)
                new_op.metadata["merged_content"] = merged_src
                new_op.metadata["primary"] = True
                rebased_ops.append(new_op)

            elif op.kind == WriteOpKind.SQL_STMT and isinstance(adapter, DuckDBSQLAdapter):
                if op.metadata.get("shadow"):
                    continue
                conflicting_cols = {
                    c_op.key.subkey
                    for c_op in concurrent_committed_ops
                    if c_op.key.adapter == adapter.name
                    and c_op.key.resource == op.key.resource
                    and op.key.overlaps(c_op.key)
                }
                if conflicting_cols and not _is_relative_or_disjoint_sql(
                    op.payload["sql"], conflicting_cols
                ):
                    return Tier2Result(
                        resolved=False,
                        reason=(
                            f"Non-relative SQL overwrite on conflicting column(s) "
                            f"{sorted(str(c) for c in conflicting_cols)} requires re-plan"
                        ),
                    )
                sql_ops_by_adapter.setdefault(adapter.name, []).append(op)
                rebased_ops.append(op)

            elif op.kind == WriteOpKind.HTTP_MUTATION and isinstance(adapter, RestMCPAdapter):
                uri = op.key.resource
                base_doc = op.payload.get("base_doc", {})
                committed_doc = adapter.get_committed_resource(uri) or {}
                proposed_doc = op.payload.get("body", {})
                ok, merged_doc, reason = merge_json_3way(
                    base_doc, committed_doc, proposed_doc
                )
                if not ok or merged_doc is None:
                    return Tier2Result(resolved=False, reason=reason)
                new_op = copy.deepcopy(op)
                new_op.metadata["merged_body"] = merged_doc
                rebased_ops.append(new_op)

            elif op.kind in (WriteOpKind.ADD_DELTA, WriteOpKind.SET_INSERT):
                rebased_ops.append(op)

            elif op.kind == WriteOpKind.SET:
                overlapping = [
                    c_op
                    for c_op in concurrent_committed_ops
                    if not c_op.metadata.get("shadow") and op.key.overlaps(c_op.key)
                ]
                if overlapping:
                    return Tier2Result(
                        resolved=False,
                        reason=f"Conflicting SET overwrite on {op.key.canonical_id()}",
                    )
                rebased_ops.append(op)

            else:
                return Tier2Result(
                    resolved=False,
                    reason=f"Unsupported op kind for Tier 2 rebase: {op.kind.value}",
                )

        # Simulate all rebased SQL ops against latest committed snapshot + invariants
        for adapter_name, ops in sql_ops_by_adapter.items():
            sql_adapter = adapters[adapter_name]
            assert isinstance(sql_adapter, DuckDBSQLAdapter)
            ok, err = sql_adapter.simulate_ops_on_latest(ops)
            if not ok:
                return Tier2Result(
                    resolved=False, reason=f"SQL rebase simulation failed: {err}"
                )

        return Tier2Result(
            resolved=True,
            rebased_ops=rebased_ops,
            reason="Deterministic Tier 2 rebase succeeded",
        )
