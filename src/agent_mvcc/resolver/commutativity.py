"""Tier 1 Resolver: Algebraic commutativity verification and zero-token merge."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_mvcc.core.types import (
    ConflictKind,
    ConflictRecord,
    WriteOp,
    WriteOpKind,
)


@dataclass
class Tier1Result:
    """Outcome of Tier 1 commutativity analysis."""

    resolved: bool
    merged_ops: list[WriteOp] = field(default_factory=list)
    reason: str = ""


def _is_true_multi_object_write_skew(
    txn_ops: list[WriteOp],
    concurrent_committed_ops: list[WriteOp],
    conflicts: list[ConflictRecord],
) -> bool:
    """Return True if a WRITE_SKEW involves disjoint write targets (cross-row / cross-resource)."""
    has_skew = any(c.kind == ConflictKind.WRITE_SKEW for c in conflicts)
    if not has_skew:
        return False
    # If there is a write-write overlap on the same target (RMW lost update), it is a
    # single-object RMW cycle rather than a disjoint-write multi-object write skew.
    active_ops = [op for op in txn_ops if not op.metadata.get("shadow")]
    comm_ops = [op for op in concurrent_committed_ops if not op.metadata.get("shadow")]
    for op in active_ops:
        if not any(
            op.key.adapter == c.key.adapter and op.key.resource == c.key.resource
            and (op.key.predicate == c.key.predicate)
            for c in comm_ops
        ):
            return True
    return False


class CommutativityChecker:
    """Checks whether conflicting writes commute algebraically at zero LLM token cost."""

    def try_resolve(
        self,
        txn_ops: list[WriteOp],
        concurrent_committed_ops: list[WriteOp],
        conflicts: list[ConflictRecord],
    ) -> Tier1Result:
        if not txn_ops:
            return Tier1Result(resolved=True, merged_ops=[], reason="Read-only transaction")

        if _is_true_multi_object_write_skew(txn_ops, concurrent_committed_ops, conflicts):
            return Tier1Result(
                resolved=False,
                reason="Multi-object write-skew requires invariant-aware re-plan",
            )

        for op in txn_ops:
            if op.metadata.get("shadow"):
                continue
            overlapping = [
                c_op
                for c_op in concurrent_committed_ops
                if not c_op.metadata.get("shadow") and op.key.overlaps(c_op.key)
            ]
            if not overlapping:
                # If no ww overlap on this op, check if same-resource AST/SQL/HTTP needs Tier 2
                if op.kind in (WriteOpKind.AST_PATCH, WriteOpKind.SQL_STMT, WriteOpKind.HTTP_MUTATION):
                    return Tier1Result(
                        resolved=False,
                        reason=f"Op kind {op.kind.value} requires Tier 2 structural rebase",
                    )
                continue
            for c_op in overlapping:
                if not self._ops_commute(op, c_op):
                    return Tier1Result(
                        resolved=False,
                        reason=(
                            f"Non-commutative write pair on {op.key.canonical_id()}: "
                            f"{op.kind.value} vs {c_op.kind.value}"
                        ),
                    )

        return Tier1Result(
            resolved=True,
            merged_ops=list(txn_ops),
            reason="All conflicting writes commute algebraically",
        )

    @staticmethod
    def _ops_commute(op1: WriteOp, op2: WriteOp) -> bool:
        if op1.kind == WriteOpKind.ADD_DELTA and op2.kind == WriteOpKind.ADD_DELTA:
            return True
        if op1.kind == WriteOpKind.SET_INSERT and op2.kind == WriteOpKind.SET_INSERT:
            return True
        if (
            op1.key.subkey is not None
            and op2.key.subkey is not None
            and not op1.key.overlaps(op2.key)
        ):
            return True
        return False
