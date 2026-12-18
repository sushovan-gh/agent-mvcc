"""Core type definitions for AgentMVCC."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, NewType, Optional

TxnId = NewType("TxnId", str)
SnapshotVersion = NewType("SnapshotVersion", int)


class IsolationMode(str, Enum):
    """Supported concurrency control isolation modes."""

    NO_CC = "no_cc"
    SI = "si"
    OCC = "occ"
    SSI = "ssi"
    AGENT_MVCC = "agent_mvcc"


class WriteOpKind(str, Enum):
    """Semantic classification of a buffered write operation."""

    SET = "set"
    ADD_DELTA = "add_delta"
    SET_INSERT = "set_insert"
    SQL_STMT = "sql_stmt"
    AST_PATCH = "ast_patch"
    HTTP_MUTATION = "http_mutation"


class ConflictKind(str, Enum):
    """Classification of detected concurrency anomalies."""

    LOST_UPDATE = "lost_update"
    WRITE_SKEW = "write_skew"
    PHANTOM = "phantom"
    NON_COMMUTATIVE = "non_commutative"


class ResolutionTier(str, Enum):
    """Cost-aware conflict resolution tier."""

    NONE = "none"
    TIER1_COMMUTATIVE = "tier1_commutative"
    TIER2_REBASE = "tier2_rebase"
    TIER3_REPLAN = "tier3_replan"
    ABORT = "abort"


class TxnState(str, Enum):
    """Lifecycle state of a transaction."""

    ACTIVE = "active"
    COMMITTED = "committed"
    ABORTED = "aborted"


_EQ_PREDICATE_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_.]*)\s*=\s*('(?:[^']*)'|-?\d+(?:\.\d+)?|true|false)\s*$",
    re.IGNORECASE,
)


def _subkeys_overlap(a: Optional[str], b: Optional[str]) -> bool:
    """Check whether two subkeys (columns, AST symbols, or JSON dot-paths) overlap."""
    if a is None or b is None or a == "*" or b == "*":
        return True
    if a == b:
        return True
    # Hierarchical dot-path overlap for JSON fields (e.g. "budget" vs "budget.spent")
    if a.startswith(b + ".") or b.startswith(a + "."):
        return True
    return False


def _predicates_overlap(p1: Optional[str], p2: Optional[str]) -> bool:
    """Conservatively check whether two SQL-like predicates may overlap."""
    if p1 is None or p2 is None:
        return True
    n1 = " ".join(p1.strip().lower().split())
    n2 = " ".join(p2.strip().lower().split())
    if n1 == n2:
        return True
    m1 = _EQ_PREDICATE_RE.match(n1)
    m2 = _EQ_PREDICATE_RE.match(n2)
    if m1 and m2:
        col1, val1 = m1.group(1), m1.group(2)
        col2, val2 = m2.group(1), m2.group(2)
        if col1 == col2:
            return val1 == val2
    # Conservatively assume overlap for complex, range, or different-column predicates
    return True


@dataclass(frozen=True)
class ResourceKey:
    """Canonical identifier for a state item across heterogeneous adapters."""

    adapter: str
    resource: str
    subkey: Optional[str] = None
    predicate: Optional[str] = None

    def overlaps(self, other: ResourceKey) -> bool:
        """Return True if two resource keys may refer to overlapping state."""
        if self.adapter != other.adapter or self.resource != other.resource:
            return False
        if not _subkeys_overlap(self.subkey, other.subkey):
            return False
        if not _predicates_overlap(self.predicate, other.predicate):
            return False
        return True

    def canonical_id(self) -> str:
        """Return a stable string identifier for serialization and logging."""
        parts = [self.adapter, self.resource]
        if self.subkey is not None:
            parts.append(f"sub={self.subkey}")
        if self.predicate is not None:
            parts.append(f"where={self.predicate}")
        return "::".join(parts)


@dataclass(frozen=True)
class ReadEntry:
    """A single recorded read within a transaction."""

    key: ResourceKey
    version_read: SnapshotVersion
    value_digest: Optional[str] = None


@dataclass
class ReadSet:
    """Collection of resources read by a transaction."""

    entries: list[ReadEntry] = field(default_factory=list)

    def add(
        self,
        key: ResourceKey,
        version_read: SnapshotVersion,
        value_digest: Optional[str] = None,
    ) -> None:
        self.entries.append(
            ReadEntry(key=key, version_read=version_read, value_digest=value_digest)
        )

    def keys(self) -> list[ResourceKey]:
        return [e.key for e in self.entries]

    def overlaps_write_set(self, write_set: WriteSet) -> list[tuple[ResourceKey, WriteOp]]:
        matches: list[tuple[ResourceKey, WriteOp]] = []
        for entry in self.entries:
            for op in write_set.ops:
                if entry.key.overlaps(op.key):
                    matches.append((entry.key, op))
        return matches


@dataclass
class WriteOp:
    """A buffered mutation staged by a transaction."""

    key: ResourceKey
    kind: WriteOpKind
    payload: Any
    base_version: SnapshotVersion
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WriteSet:
    """Collection of buffered writes staged by a transaction."""

    ops: list[WriteOp] = field(default_factory=list)

    def add(self, op: WriteOp) -> None:
        self.ops.append(op)

    def keys(self) -> list[ResourceKey]:
        return [op.key for op in self.ops]

    def by_adapter(self) -> dict[str, list[WriteOp]]:
        grouped: dict[str, list[WriteOp]] = {}
        for op in self.ops:
            grouped.setdefault(op.key.adapter, []).append(op)
        return grouped

    def overlaps_write_set(self, other: WriteSet) -> list[tuple[WriteOp, WriteOp]]:
        matches: list[tuple[WriteOp, WriteOp]] = []
        for op1 in self.ops:
            for op2 in other.ops:
                if op1.key.overlaps(op2.key):
                    matches.append((op1, op2))
        return matches


@dataclass
class ConflictRecord:
    """Structured record of a detected concurrency conflict."""

    kind: ConflictKind
    txn_id: TxnId
    conflicting_txn_id: TxnId
    keys: list[ResourceKey]
    detail: str


@dataclass
class CommitResult:
    """Outcome and telemetry returned by TransactionCoordinator.commit()."""

    txn_id: TxnId
    committed: bool
    commit_version: Optional[SnapshotVersion]
    isolation_mode: IsolationMode
    resolution_tier: ResolutionTier
    conflicts_detected: list[ConflictRecord] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens_saved_estimate: int = 0
    replan_tokens_used: int = 0
    abort_reason: Optional[str] = None
