"""TransactionCoordinator supporting NO_CC, SI, OCC, SSI, and AGENT_MVCC."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Callable, Optional
import uuid

from agent_mvcc.adapters.base import StateAdapter
from agent_mvcc.core.ssi_graph import EdgeKind, SSIGraph
from agent_mvcc.core.types import (
    CommitResult,
    ConflictKind,
    ConflictRecord,
    IsolationMode,
    ReadSet,
    ResolutionTier,
    ResourceKey,
    SnapshotVersion,
    TxnId,
    TxnState,
    WriteOp,
    WriteSet,
)
from agent_mvcc.resolver.commutativity import CommutativityChecker
from agent_mvcc.resolver.cost_model import CostConfig, CostModel
from agent_mvcc.resolver.rebase import DeterministicRebaser
from agent_mvcc.resolver.replan import MinimalReplanGenerator, ReplanCallback

InvariantFn = Callable[[dict[str, StateAdapter]], bool]


@dataclass
class Transaction:
    """Active or completed transaction handle."""

    txn_id: TxnId
    start_ts: SnapshotVersion
    agent_id: str = "agent"
    state: TxnState = TxnState.ACTIVE
    commit_ts: Optional[SnapshotVersion] = None
    read_set: ReadSet = field(default_factory=ReadSet)
    write_set: WriteSet = field(default_factory=WriteSet)
    replan_callback: Optional[ReplanCallback] = None
    invariants: list[tuple[str, InvariantFn]] = field(default_factory=list)


class TransactionCoordinator:
    """Coordinates MVCC snapshots, SSI conflict detection, and 3-tier resolution."""

    def __init__(
        self,
        mode: IsolationMode = IsolationMode.AGENT_MVCC,
        cost_config: Optional[CostConfig] = None,
        enable_tier1: bool = True,
        enable_tier2: bool = True,
        enable_tier3: bool = True,
    ) -> None:
        self.mode = mode
        self.enable_tier1 = enable_tier1
        self.enable_tier2 = enable_tier2
        self.enable_tier3 = enable_tier3
        self.current_version: SnapshotVersion = SnapshotVersion(0)
        self.adapters: dict[str, StateAdapter] = {}
        self.ssi_graph = SSIGraph()
        self.cost_model = CostModel(cost_config)
        self._tier1 = CommutativityChecker()
        self._tier2 = DeterministicRebaser()
        self._tier3 = MinimalReplanGenerator()
        self._lock = threading.RLock()
        self._active_txns: dict[TxnId, Transaction] = {}
        self._committed_txns: list[Transaction] = []
        self._global_invariants: list[tuple[str, InvariantFn]] = []

    def register_adapter(self, adapter: StateAdapter) -> None:
        with self._lock:
            self.adapters[adapter.name] = adapter

    def register_invariant(self, name: str, fn: InvariantFn) -> None:
        """Register a global cross-state invariant verified on every commit."""
        with self._lock:
            self._global_invariants.append((name, fn))

    def begin(
        self,
        agent_id: str = "agent",
        replan_callback: Optional[ReplanCallback] = None,
        invariants: Optional[list[tuple[str, InvariantFn]]] = None,
    ) -> Transaction:
        with self._lock:
            txn_id = TxnId(f"txn-{uuid.uuid4().hex[:10]}")
            start_ts = self.current_version
            txn = Transaction(
                txn_id=txn_id,
                start_ts=start_ts,
                agent_id=agent_id,
                replan_callback=replan_callback,
                invariants=list(invariants or []),
            )
            for adapter in self.adapters.values():
                adapter.begin_txn(txn_id, start_ts)
            self._active_txns[txn_id] = txn
            self.ssi_graph.register_txn(txn_id, start_ts)
            return txn

    def abort(self, txn: Transaction, reason: str = "explicit abort") -> CommitResult:
        with self._lock:
            self._rollback_txn(txn)
            return CommitResult(
                txn_id=txn.txn_id,
                committed=False,
                commit_version=None,
                isolation_mode=self.mode,
                resolution_tier=ResolutionTier.ABORT,
                abort_reason=reason,
            )

    def _rollback_txn(self, txn: Transaction) -> None:
        txn.state = TxnState.ABORTED
        self._active_txns.pop(txn.txn_id, None)
        self.ssi_graph.mark_aborted(txn.txn_id)
        for adapter in self.adapters.values():
            adapter.rollback(txn.txn_id)

    def _check_invariants(self, txn: Transaction) -> list[str]:
        violated: list[str] = []
        for name, fn in [*self._global_invariants, *txn.invariants]:
            if not fn(self.adapters):
                violated.append(name)
        return violated

    def _apply_atomically(
        self,
        txn: Transaction,
        ops: list[WriteOp],
        check_invariants: bool = True,
    ) -> tuple[bool, Optional[SnapshotVersion], list[str], Optional[str]]:
        """Atomically apply ops across all adapters, rolling back all on any failure."""
        prev_version = self.current_version
        next_version = SnapshotVersion(prev_version + 1)
        ops_by_adapter: dict[str, list[WriteOp]] = {}
        for op in ops:
            ops_by_adapter.setdefault(op.key.adapter, []).append(op)

        applied_adapters: list[tuple[StateAdapter, SnapshotVersion]] = []
        try:
            for name, adapter in self.adapters.items():
                adapter_ops = ops_by_adapter.get(name, [])
                if adapter_ops:
                    adapter_prev = adapter.current_version
                    adapter.validate_and_apply(txn.txn_id, adapter_ops, next_version)
                    applied_adapters.append((adapter, adapter_prev))
                else:
                    # Keep non-mutated adapters aligned in version / clean up txn handle
                    adapter.rollback(txn.txn_id)

            if check_invariants:
                violated = self._check_invariants(txn)
                if violated:
                    for adapter, adapter_prev in applied_adapters:
                        adapter.restore_version(adapter_prev)
                    return False, None, violated, f"Invariant(s) violated: {', '.join(violated)}"

            self.current_version = next_version
            return True, next_version, [], None
        except Exception as exc:
            for adapter, adapter_prev in applied_adapters:
                adapter.restore_version(adapter_prev)
            return False, None, [], str(exc)

    def _detect_conflicts(
        self, txn: Transaction
    ) -> tuple[list[ConflictRecord], list[WriteOp]]:
        """Detect ww, rw, and SSI write-skew conflicts against concurrent transactions."""
        conflicts: list[ConflictRecord] = []
        concurrent_committed_ops: list[WriteOp] = []
        concurrent_committed = [
            c for c in self._committed_txns if c.commit_ts is not None and c.commit_ts > txn.start_ts
        ]

        for other in concurrent_committed:
            concurrent_committed_ops.extend(other.write_set.ops)

            # 1. Write-Write (First-Committer-Wins / Lost Update)
            ww_matches = txn.write_set.overlaps_write_set(other.write_set)
            if ww_matches:
                keys = [op1.key for op1, _ in ww_matches]
                self.ssi_graph.add_edge(other.txn_id, txn.txn_id, EdgeKind.WW, keys[0])
                conflicts.append(
                    ConflictRecord(
                        kind=ConflictKind.LOST_UPDATE,
                        txn_id=txn.txn_id,
                        conflicting_txn_id=other.txn_id,
                        keys=keys,
                        detail=f"Write-write conflict with committed {other.txn_id}",
                    )
                )

            # 2. Read-Write anti-dependency: txn read a version overwritten by other
            rw_out = txn.read_set.overlaps_write_set(other.write_set)
            if rw_out:
                keys = [k for k, _ in rw_out]
                for k in keys:
                    self.ssi_graph.add_edge(txn.txn_id, other.txn_id, EdgeKind.RW, k)
                if self.mode == IsolationMode.OCC and not ww_matches:
                    conflicts.append(
                        ConflictRecord(
                            kind=ConflictKind.LOST_UPDATE,
                            txn_id=txn.txn_id,
                            conflicting_txn_id=other.txn_id,
                            keys=keys,
                            detail=f"OCC read-write conflict with committed {other.txn_id}",
                        )
                    )

            # 3. Reverse Read-Write anti-dependency: other read a version txn is overwriting
            rw_in = other.read_set.overlaps_write_set(txn.write_set)
            if rw_in:
                keys = [k for k, _ in rw_in]
                for k in keys:
                    self.ssi_graph.add_edge(other.txn_id, txn.txn_id, EdgeKind.RW, k)

        # Record WR edges from earlier committed txns (commit_ts <= start_ts) for DSG completeness
        for earlier in self._committed_txns:
            if earlier.commit_ts is not None and earlier.commit_ts <= txn.start_ts:
                wr_matches = txn.read_set.overlaps_write_set(earlier.write_set)
                if wr_matches:
                    self.ssi_graph.add_edge(
                        earlier.txn_id, txn.txn_id, EdgeKind.WR, wr_matches[0][0]
                    )

        # Record RW edges from other still-active txns whose read_set overlaps txn.write_set
        for active in self._active_txns.values():
            if active.txn_id == txn.txn_id:
                continue
            rw_active = active.read_set.overlaps_write_set(txn.write_set)
            if rw_active:
                for k, _ in rw_active:
                    self.ssi_graph.add_edge(active.txn_id, txn.txn_id, EdgeKind.RW, k)

        # 4. In SSI / AGENT_MVCC: check for DSG cycle or Cahill dangerous structure (write skew)
        if self.mode in (IsolationMode.SSI, IsolationMode.AGENT_MVCC):
            cycle = self.ssi_graph.detect_cycle(txn.txn_id)
            dangerous = self.ssi_graph.has_dangerous_structure(txn.txn_id)
            if cycle is not None or dangerous:
                cycle_str = " -> ".join(cycle) if cycle else f"dangerous-structure({txn.txn_id})"
                involved_keys: list[ResourceKey] = list(
                    dict.fromkeys([*txn.read_set.keys(), *txn.write_set.keys()])
                )
                conflicting_peer = (
                    cycle[1]
                    if cycle and len(cycle) > 1
                    else (concurrent_committed[-1].txn_id if concurrent_committed else txn.txn_id)
                )
                conflicts.append(
                    ConflictRecord(
                        kind=ConflictKind.WRITE_SKEW,
                        txn_id=txn.txn_id,
                        conflicting_txn_id=conflicting_peer,
                        keys=involved_keys,
                        detail=f"SSI rw-antidependency anomaly detected: {cycle_str}",
                    )
                )

        return conflicts, concurrent_committed_ops

    def commit(self, txn: Transaction) -> CommitResult:
        """Validate, resolve (if AGENT_MVCC), and atomically commit a transaction."""
        t0 = time.perf_counter()
        with self._lock:
            if txn.state != TxnState.ACTIVE:
                return CommitResult(
                    txn_id=txn.txn_id,
                    committed=False,
                    commit_version=None,
                    isolation_mode=self.mode,
                    resolution_tier=ResolutionTier.ABORT,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    abort_reason=f"Transaction is not active (state={txn.state.value})",
                )

            # Mode 0: NO_CC — apply directly without conflict or invariant checks
            if self.mode == IsolationMode.NO_CC:
                ok, new_ver, _, err = self._apply_atomically(
                    txn, txn.write_set.ops, check_invariants=False
                )
                if not ok:
                    self._rollback_txn(txn)
                    return CommitResult(
                        txn_id=txn.txn_id,
                        committed=False,
                        commit_version=None,
                        isolation_mode=self.mode,
                        resolution_tier=ResolutionTier.ABORT,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        abort_reason=err,
                    )
                return self._finalize_commit(
                    txn, new_ver, ResolutionTier.NONE, [], t0
                )

            conflicts, concurrent_committed_ops = self._detect_conflicts(txn)

            # No conflicts detected -> attempt clean commit
            if not conflicts:
                ok, new_ver, violated, err = self._apply_atomically(
                    txn, txn.write_set.ops, check_invariants=True
                )
                if ok and new_ver is not None:
                    return self._finalize_commit(
                        txn, new_ver, ResolutionTier.NONE, [], t0
                    )
                # If an invariant was violated under AGENT_MVCC, escalate to Tier 3
                if violated and self.mode == IsolationMode.AGENT_MVCC:
                    conflicts.append(
                        ConflictRecord(
                            kind=ConflictKind.NON_COMMUTATIVE,
                            txn_id=txn.txn_id,
                            conflicting_txn_id=txn.txn_id,
                            keys=list(dict.fromkeys([*txn.read_set.keys(), *txn.write_set.keys()])),
                            detail=f"Post-commit invariant violation: {', '.join(violated)}",
                        )
                    )
                else:
                    self._rollback_txn(txn)
                    return CommitResult(
                        txn_id=txn.txn_id,
                        committed=False,
                        commit_version=None,
                        isolation_mode=self.mode,
                        resolution_tier=ResolutionTier.ABORT,
                        conflicts_detected=conflicts,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        abort_reason=err,
                    )

            # Modes SI, OCC, SSI: abort immediately on detected conflicts
            if self.mode in (IsolationMode.SI, IsolationMode.OCC, IsolationMode.SSI):
                self._rollback_txn(txn)
                return CommitResult(
                    txn_id=txn.txn_id,
                    committed=False,
                    commit_version=None,
                    isolation_mode=self.mode,
                    resolution_tier=ResolutionTier.ABORT,
                    conflicts_detected=conflicts,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    abort_reason="; ".join(c.detail for c in conflicts),
                )

            # Mode AGENT_MVCC: Cost-aware 3-tier conflict resolution
            violated_invariants: list[str] = []

            # Tier 1: Algebraic Commutativity
            if self.enable_tier1:
                t1 = self._tier1.try_resolve(
                    txn.write_set.ops, concurrent_committed_ops, conflicts
                )
                if t1.resolved:
                    ok, new_ver, violated, _ = self._apply_atomically(
                        txn, t1.merged_ops, check_invariants=True
                    )
                    if ok and new_ver is not None:
                        return self._finalize_commit(
                            txn,
                            new_ver,
                            ResolutionTier.TIER1_COMMUTATIVE,
                            conflicts,
                            t0,
                        )
                    violated_invariants.extend(violated)

            # Tier 2: Deterministic AST / SQL / JSON Rebase
            if self.enable_tier2:
                t2 = self._tier2.try_resolve(
                    txn.write_set.ops,
                    concurrent_committed_ops,
                    conflicts,
                    self.adapters,
                    txn.start_ts,
                )
                if t2.resolved:
                    ok, new_ver, violated, _ = self._apply_atomically(
                        txn, t2.rebased_ops, check_invariants=True
                    )
                    if ok and new_ver is not None:
                        txn.write_set = WriteSet(ops=t2.rebased_ops)
                        return self._finalize_commit(
                            txn,
                            new_ver,
                            ResolutionTier.TIER2_REBASE,
                            conflicts,
                            t0,
                        )
                    violated_invariants.extend(violated)

            # Tier 3: Minimal-Context Re-plan
            replan_tokens_used = 0
            abort_msg = "; ".join(c.detail for c in conflicts)
            if self.enable_tier3:
                t3 = self._tier3.try_replan(
                    txn_id=txn.txn_id,
                    start_ts=txn.start_ts,
                    latest_version=self.current_version,
                    conflicts=conflicts,
                    adapters=self.adapters,
                    replan_callback=txn.replan_callback,
                    max_token_budget=self.cost_model.config.max_replan_token_budget,
                    violated_invariants=violated_invariants,
                )
                replan_tokens_used = t3.replan_tokens_used
                if t3.resolved:
                    ok, new_ver, violated, err = self._apply_atomically(
                        txn, t3.revised_ops, check_invariants=True
                    )
                    if ok and new_ver is not None:
                        # Update txn.write_set to reflect the actually committed revised ops
                        txn.write_set = WriteSet(ops=t3.revised_ops)
                        return self._finalize_commit(
                            txn,
                            new_ver,
                            ResolutionTier.TIER3_REPLAN,
                            conflicts,
                            t0,
                            replan_tokens_used=t3.replan_tokens_used,
                        )
                    abort_msg = err or f"Re-planned ops violated invariants: {violated}"
                else:
                    abort_msg = t3.reason

            # Final fallback: Abort cleanly
            self._rollback_txn(txn)
            return CommitResult(
                txn_id=txn.txn_id,
                committed=False,
                commit_version=None,
                isolation_mode=self.mode,
                resolution_tier=ResolutionTier.ABORT,
                conflicts_detected=conflicts,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                replan_tokens_used=replan_tokens_used,
                abort_reason=abort_msg,
            )

    def _finalize_commit(
        self,
        txn: Transaction,
        commit_version: Optional[SnapshotVersion],
        tier: ResolutionTier,
        conflicts: list[ConflictRecord],
        t0: float,
        replan_tokens_used: int = 0,
    ) -> CommitResult:
        txn.state = TxnState.COMMITTED
        txn.commit_ts = commit_version
        self._active_txns.pop(txn.txn_id, None)
        self._committed_txns.append(txn)
        if commit_version is not None:
            self.ssi_graph.mark_committed(txn.txn_id, commit_version)

        tokens_saved = self.cost_model.estimate_tokens_saved(
            tier=tier,
            num_reads=len(txn.read_set.entries),
            num_writes=len(txn.write_set.ops),
            replan_tokens_used=replan_tokens_used,
        )
        return CommitResult(
            txn_id=txn.txn_id,
            committed=True,
            commit_version=commit_version,
            isolation_mode=self.mode,
            resolution_tier=tier,
            conflicts_detected=conflicts,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            tokens_saved_estimate=tokens_saved,
            replan_tokens_used=replan_tokens_used,
        )
