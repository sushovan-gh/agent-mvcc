"""Tier 3 Resolver: Minimal-context semantic re-plan generator."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Optional

from agent_mvcc.adapters.base import StateAdapter
from agent_mvcc.core.types import (
    ConflictRecord,
    ResourceKey,
    SnapshotVersion,
    TxnId,
    WriteOp,
)


@dataclass
class MinimalReplanContext:
    """Compact conflict context passed to an agent for minimal-token re-planning."""

    txn_id: TxnId
    start_ts: SnapshotVersion
    latest_version: SnapshotVersion
    conflict_records: list[ConflictRecord]
    conflicting_keys: list[ResourceKey]
    committed_deltas: dict[str, Any]
    violated_invariants: list[str] = field(default_factory=list)
    estimated_prompt_tokens: int = 0


ReplanCallback = Callable[[MinimalReplanContext], Optional[list[WriteOp]]]


@dataclass
class Tier3Result:
    """Outcome of Tier 3 minimal-context re-plan."""

    resolved: bool
    revised_ops: list[WriteOp] = field(default_factory=list)
    context: Optional[MinimalReplanContext] = None
    replan_tokens_used: int = 0
    reason: str = ""


class MinimalReplanGenerator:
    """Constructs minimal conflict deltas and invokes the agent's ReplanCallback."""

    def build_context(
        self,
        txn_id: TxnId,
        start_ts: SnapshotVersion,
        latest_version: SnapshotVersion,
        conflicts: list[ConflictRecord],
        adapters: dict[str, StateAdapter],
        violated_invariants: Optional[list[str]] = None,
    ) -> MinimalReplanContext:
        conflicting_keys: list[ResourceKey] = []
        seen: set[ResourceKey] = set()
        for c in conflicts:
            for k in c.keys:
                if k not in seen:
                    seen.add(k)
                    conflicting_keys.append(k)

        deltas: dict[str, Any] = {}
        for adapter_name, adapter in adapters.items():
            adapter_keys = [k for k in conflicting_keys if k.adapter == adapter_name]
            if adapter_keys:
                d = adapter.get_committed_delta(start_ts, adapter_keys)
                if d:
                    deltas[adapter_name] = d

        payload_for_estimate = {
            "conflicts": [
                {
                    "kind": c.kind.value,
                    "detail": c.detail,
                    "keys": [k.canonical_id() for k in c.keys],
                }
                for c in conflicts
            ],
            "deltas": deltas,
            "violated_invariants": violated_invariants or [],
        }
        serialized = json.dumps(payload_for_estimate, default=str)
        est_tokens = max(1, len(serialized) // 4)

        return MinimalReplanContext(
            txn_id=txn_id,
            start_ts=start_ts,
            latest_version=latest_version,
            conflict_records=list(conflicts),
            conflicting_keys=conflicting_keys,
            committed_deltas=deltas,
            violated_invariants=list(violated_invariants or []),
            estimated_prompt_tokens=est_tokens,
        )

    def try_replan(
        self,
        txn_id: TxnId,
        start_ts: SnapshotVersion,
        latest_version: SnapshotVersion,
        conflicts: list[ConflictRecord],
        adapters: dict[str, StateAdapter],
        replan_callback: Optional[ReplanCallback],
        max_token_budget: int,
        violated_invariants: Optional[list[str]] = None,
    ) -> Tier3Result:
        ctx = self.build_context(
            txn_id=txn_id,
            start_ts=start_ts,
            latest_version=latest_version,
            conflicts=conflicts,
            adapters=adapters,
            violated_invariants=violated_invariants,
        )
        if replan_callback is None:
            return Tier3Result(
                resolved=False,
                context=ctx,
                reason="No ReplanCallback registered for Tier 3 resolution",
            )
        if ctx.estimated_prompt_tokens > max_token_budget:
            return Tier3Result(
                resolved=False,
                context=ctx,
                reason=(
                    f"Minimal re-plan prompt ({ctx.estimated_prompt_tokens} tokens) "
                    f"exceeds budget ({max_token_budget})"
                ),
            )

        revised = replan_callback(ctx)
        if revised is None:
            return Tier3Result(
                resolved=False,
                context=ctx,
                replan_tokens_used=ctx.estimated_prompt_tokens,
                reason="ReplanCallback declined resolution and requested abort",
            )

        return Tier3Result(
            resolved=True,
            revised_ops=list(revised),
            context=ctx,
            replan_tokens_used=ctx.estimated_prompt_tokens,
            reason="Minimal-context Tier 3 re-plan produced revised WriteOps",
        )
