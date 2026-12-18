"""Abstract StateAdapter interface for heterogeneous backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent_mvcc.core.types import ResourceKey, SnapshotVersion, TxnId, WriteOp


class StateAdapter(ABC):
    """Protocol implemented by SQL, Git/FS, and REST/MCP state adapters."""

    name: str
    current_version: SnapshotVersion

    @abstractmethod
    def begin_txn(self, txn_id: TxnId, snapshot_version: SnapshotVersion) -> None:
        """Initialize an isolated snapshot or overlay for txn_id at snapshot_version."""

    @abstractmethod
    def stage_write(self, txn_id: TxnId, op: WriteOp) -> None:
        """Buffer a write operation inside the transaction's private workspace."""

    @abstractmethod
    def get_committed_delta(
        self, since_version: SnapshotVersion, keys: list[ResourceKey]
    ) -> dict[str, Any]:
        """Return a compact summary of committed changes since since_version for keys."""

    @abstractmethod
    def validate_and_apply(
        self,
        txn_id: TxnId,
        ops: list[WriteOp],
        commit_version: SnapshotVersion,
    ) -> None:
        """Validate and atomically apply ops at commit_version."""

    @abstractmethod
    def rollback(self, txn_id: TxnId) -> None:
        """Discard any private state and run compensation hooks for txn_id."""

    @abstractmethod
    def restore_version(self, version: SnapshotVersion) -> None:
        """Restore committed state to an earlier version (used on multi-adapter abort)."""

    @abstractmethod
    def current_state_hash(self) -> str:
        """Return a deterministic SHA-256 hex digest of the current committed state."""
