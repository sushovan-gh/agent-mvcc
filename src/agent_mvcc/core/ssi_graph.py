"""Dependency Serialization Graph (DSG) and SSI rw-antidependency tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from agent_mvcc.core.types import ResourceKey, SnapshotVersion, TxnId, TxnState


class EdgeKind(str, Enum):
    """Dependency edge types in the serialization graph."""

    WW = "ww"  # Write-Write dependency
    WR = "wr"  # Write-Read dependency
    RW = "rw"  # Read-Write anti-dependency (T1 read old version overwritten by T2)


@dataclass(frozen=True)
class DependencyEdge:
    """Directed edge in the Dependency Serialization Graph."""

    src: TxnId
    dst: TxnId
    kind: EdgeKind
    key: ResourceKey


@dataclass
class TxnNode:
    """Per-transaction state tracked in the SSI graph."""

    txn_id: TxnId
    start_ts: SnapshotVersion
    commit_ts: Optional[SnapshotVersion] = None
    state: TxnState = TxnState.ACTIVE
    in_conflict: bool = False
    out_conflict: bool = False


class SSIGraph:
    """Tracks ww, wr, and rw edges and detects write-skew cycles & dangerous structures.

    Implements Cahill/Fekete-style Serializable Snapshot Isolation (SSI) tracking:
    - Each rw-antidependency T1 --rw--> T2 marks out_conflict[T1] and in_conflict[T2].
    - Detects explicit directed cycles (2-txn and multi-txn write skew) in the DSG.
    - Detects Cahill dangerous structures (consecutive rw-edges through a pivot).
    """

    def __init__(self) -> None:
        self._nodes: dict[TxnId, TxnNode] = {}
        self._edges: set[DependencyEdge] = set()
        self._outgoing: dict[TxnId, list[DependencyEdge]] = {}
        self._incoming: dict[TxnId, list[DependencyEdge]] = {}

    def register_txn(self, txn_id: TxnId, start_ts: SnapshotVersion) -> None:
        self._nodes[txn_id] = TxnNode(txn_id=txn_id, start_ts=start_ts)
        self._outgoing.setdefault(txn_id, [])
        self._incoming.setdefault(txn_id, [])

    def mark_committed(self, txn_id: TxnId, commit_ts: SnapshotVersion) -> None:
        node = self._nodes[txn_id]
        node.state = TxnState.COMMITTED
        node.commit_ts = commit_ts

    def mark_aborted(self, txn_id: TxnId) -> None:
        node = self._nodes[txn_id]
        node.state = TxnState.ABORTED
        # Remove edges involving an aborted transaction so they cannot cause false cycles
        to_remove = [
            e for e in self._edges if e.src == txn_id or e.dst == txn_id
        ]
        for edge in to_remove:
            self._edges.discard(edge)
            if edge in self._outgoing.get(edge.src, []):
                self._outgoing[edge.src].remove(edge)
            if edge in self._incoming.get(edge.dst, []):
                self._incoming[edge.dst].remove(edge)
        self._recompute_conflict_flags()

    def _recompute_conflict_flags(self) -> None:
        for node in self._nodes.values():
            node.in_conflict = False
            node.out_conflict = False
        for edge in self._edges:
            if edge.kind == EdgeKind.RW:
                self._nodes[edge.src].out_conflict = True
                self._nodes[edge.dst].in_conflict = True

    def add_edge(
        self, src: TxnId, dst: TxnId, kind: EdgeKind, key: ResourceKey
    ) -> None:
        if src == dst:
            return
        if src not in self._nodes or dst not in self._nodes:
            return
        if (
            self._nodes[src].state == TxnState.ABORTED
            or self._nodes[dst].state == TxnState.ABORTED
        ):
            return
        edge = DependencyEdge(src=src, dst=dst, kind=kind, key=key)
        if edge in self._edges:
            return
        self._edges.add(edge)
        self._outgoing[src].append(edge)
        self._incoming[dst].append(edge)
        if kind == EdgeKind.RW:
            self._nodes[src].out_conflict = True
            self._nodes[dst].in_conflict = True

    def detect_cycle(self, start_txn: TxnId) -> Optional[list[TxnId]]:
        """Return a directed cycle containing start_txn in the DSG, or None."""
        if start_txn not in self._nodes:
            return None

        visited: set[TxnId] = set()
        path: list[TxnId] = [start_txn]

        def dfs(curr: TxnId) -> Optional[list[TxnId]]:
            for edge in self._outgoing.get(curr, []):
                nxt = edge.dst
                if self._nodes[nxt].state == TxnState.ABORTED:
                    continue
                if nxt == start_txn:
                    return path + [start_txn]
                if nxt not in visited:
                    visited.add(nxt)
                    path.append(nxt)
                    found = dfs(nxt)
                    if found is not None:
                        return found
                    path.pop()
            return None

        return dfs(start_txn)

    def has_dangerous_structure(self, txn_id: TxnId) -> bool:
        """Return True if txn_id participates in a Cahill SSI dangerous structure.

        A dangerous structure exists when there are two consecutive rw-edges
        T1 --rw--> T2 --rw--> T3 where T3 is already committed (or committing),
        and either txn_id is the pivot T2 or txn_id is T1/T3 adjacent to a
        committed/committing pivot with both in_conflict and out_conflict.
        """
        node = self._nodes.get(txn_id)
        if node is None:
            return False

        # Case 1: txn_id itself is a pivot (in_conflict and out_conflict)
        if node.in_conflict and node.out_conflict:
            has_committed_out = any(
                e.kind == EdgeKind.RW
                and self._nodes[e.dst].state == TxnState.COMMITTED
                for e in self._outgoing.get(txn_id, [])
            )
            has_committed_in = any(
                e.kind == EdgeKind.RW
                and self._nodes[e.src].state == TxnState.COMMITTED
                for e in self._incoming.get(txn_id, [])
            )
            if has_committed_out or has_committed_in:
                return True

        # Case 2: txn_id has an incoming rw-edge from a committed pivot
        for e in self._incoming.get(txn_id, []):
            if e.kind == EdgeKind.RW:
                src_node = self._nodes[e.src]
                if (
                    src_node.state == TxnState.COMMITTED
                    and src_node.in_conflict
                    and src_node.out_conflict
                ):
                    return True

        # Case 3: txn_id has an outgoing rw-edge to a committed pivot
        for e in self._outgoing.get(txn_id, []):
            if e.kind == EdgeKind.RW:
                dst_node = self._nodes[e.dst]
                if (
                    dst_node.state == TxnState.COMMITTED
                    and dst_node.in_conflict
                    and dst_node.out_conflict
                ):
                    return True

        return False

    def get_node(self, txn_id: TxnId) -> Optional[TxnNode]:
        return self._nodes.get(txn_id)

    def get_edges(self, kind: Optional[EdgeKind] = None) -> list[DependencyEdge]:
        if kind is None:
            return list(self._edges)
        return [e for e in self._edges if e.kind == kind]
