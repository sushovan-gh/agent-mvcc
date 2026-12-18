"""Pluggable REST / MCP API StateAdapter with ETags, idempotency keys, and field-level tracking."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from typing import TYPE_CHECKING, Any, Callable, Optional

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


def _get_nested(doc: dict[str, Any], path: str) -> Any:
    curr: Any = doc
    for part in path.split("."):
        if not isinstance(curr, dict) or part not in curr:
            return None
        curr = curr[part]
    return curr


def _set_nested(doc: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    curr = doc
    for part in parts[:-1]:
        if part not in curr or not isinstance(curr[part], dict):
            curr[part] = {}
        curr = curr[part]
    curr[parts[-1]] = value


def _flatten_paths(obj: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obj.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out.update(_flatten_paths(v, p))
        else:
            out[p] = v
    return out


class RestMCPAdapter(StateAdapter):
    """In-memory / pluggable REST & MCP JSON resource store with MVCC snapshots."""

    def __init__(self, name: str = "rest_mcp") -> None:
        self.name = name
        self.current_version: SnapshotVersion = SnapshotVersion(0)
        self._lock = threading.RLock()
        self._snapshots: dict[SnapshotVersion, dict[str, dict[str, Any]]] = {
            SnapshotVersion(0): {}
        }
        self._txn_overlays: dict[TxnId, dict[str, dict[str, Any]]] = {}
        self._staged_ops: dict[TxnId, list[WriteOp]] = {}
        self._txn_touched_uris: dict[TxnId, set[str]] = {}
        self._idempotency_keys: set[str] = set()
        self._compensations: dict[str, list[Callable[[TxnId, str], None]]] = {}
        self.compensation_log: list[tuple[TxnId, str]] = []

    def seed_resource(self, uri: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._snapshots[self.current_version][uri] = copy.deepcopy(body)

    def register_compensation(
        self, uri: str, hook: Callable[[TxnId, str], None]
    ) -> None:
        with self._lock:
            self._compensations.setdefault(uri, []).append(hook)

    def begin_txn(self, txn_id: TxnId, snapshot_version: SnapshotVersion) -> None:
        with self._lock:
            snap = self._snapshots.get(snapshot_version, self._snapshots[self.current_version])
            self._txn_overlays[txn_id] = copy.deepcopy(snap)
            self._staged_ops[txn_id] = []
            self._txn_touched_uris[txn_id] = set()

    def get(
        self,
        txn: Transaction,
        uri: str,
        fields: Optional[list[str]] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Read a resource from txn's snapshot, returning (body, etag) and recording ReadSet."""
        doc = self._txn_overlays[txn.txn_id].get(uri)
        etag = f'"{uri}-v{txn.start_ts}"'
        digest = hashlib.sha256(
            json.dumps(doc, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        if fields:
            for field_path in fields:
                txn.read_set.add(
                    ResourceKey(adapter=self.name, resource=uri, subkey=field_path),
                    txn.start_ts,
                    value_digest=digest,
                )
        else:
            txn.read_set.add(
                ResourceKey(adapter=self.name, resource=uri, subkey=None),
                txn.start_ts,
                value_digest=digest,
            )
        return copy.deepcopy(doc), etag

    def put(
        self,
        txn: Transaction,
        uri: str,
        body: dict[str, Any],
        idempotency_key: Optional[str] = None,
    ) -> None:
        """Stage a full resource replacement (HTTP PUT)."""
        base_doc = copy.deepcopy(self._snapshots.get(txn.start_ts, {}).get(uri, {}))
        self._txn_overlays[txn.txn_id][uri] = copy.deepcopy(body)
        op = WriteOp(
            key=ResourceKey(adapter=self.name, resource=uri, subkey=None),
            kind=WriteOpKind.HTTP_MUTATION,
            payload={
                "method": "PUT",
                "uri": uri,
                "base_doc": base_doc,
                "body": copy.deepcopy(body),
                "idempotency_key": idempotency_key,
            },
            base_version=txn.start_ts,
        )
        txn.write_set.add(op)
        self.stage_write(txn.txn_id, op)

    def patch(
        self,
        txn: Transaction,
        uri: str,
        patch_dict: dict[str, Any],
        idempotency_key: Optional[str] = None,
    ) -> None:
        """Stage field-level JSON updates (HTTP PATCH)."""
        doc = self._txn_overlays[txn.txn_id].setdefault(uri, {})
        flat = _flatten_paths(patch_dict)
        for field_path, val in flat.items():
            _set_nested(doc, field_path, copy.deepcopy(val))
            op = WriteOp(
                key=ResourceKey(adapter=self.name, resource=uri, subkey=field_path),
                kind=WriteOpKind.SET,
                payload={
                    "uri": uri,
                    "field_path": field_path,
                    "value": copy.deepcopy(val),
                    "idempotency_key": idempotency_key,
                },
                base_version=txn.start_ts,
            )
            txn.write_set.add(op)
            self.stage_write(txn.txn_id, op)

    def increment(
        self,
        txn: Transaction,
        uri: str,
        field_path: str,
        delta: int | float,
        idempotency_key: Optional[str] = None,
    ) -> None:
        """Stage a commutative numeric delta update."""
        doc = self._txn_overlays[txn.txn_id].setdefault(uri, {})
        cur = _get_nested(doc, field_path) or 0
        _set_nested(doc, field_path, cur + delta)
        op = WriteOp(
            key=ResourceKey(adapter=self.name, resource=uri, subkey=field_path),
            kind=WriteOpKind.ADD_DELTA,
            payload={
                "uri": uri,
                "field_path": field_path,
                "delta": delta,
                "idempotency_key": idempotency_key,
            },
            base_version=txn.start_ts,
        )
        txn.write_set.add(op)
        self.stage_write(txn.txn_id, op)

    def add_to_set(
        self,
        txn: Transaction,
        uri: str,
        field_path: str,
        element: Any,
        idempotency_key: Optional[str] = None,
    ) -> None:
        """Stage a commutative set-insertion update."""
        doc = self._txn_overlays[txn.txn_id].setdefault(uri, {})
        cur = _get_nested(doc, field_path)
        items = list(cur) if isinstance(cur, list) else []
        if element not in items:
            items.append(element)
        _set_nested(doc, field_path, items)
        op = WriteOp(
            key=ResourceKey(adapter=self.name, resource=uri, subkey=field_path),
            kind=WriteOpKind.SET_INSERT,
            payload={
                "uri": uri,
                "field_path": field_path,
                "element": copy.deepcopy(element),
                "idempotency_key": idempotency_key,
            },
            base_version=txn.start_ts,
        )
        txn.write_set.add(op)
        self.stage_write(txn.txn_id, op)

    def stage_write(self, txn_id: TxnId, op: WriteOp) -> None:
        with self._lock:
            self._staged_ops.setdefault(txn_id, []).append(op)
            self._txn_touched_uris.setdefault(txn_id, set()).add(op.key.resource)

    def get_committed_resource(self, uri: str) -> Optional[dict[str, Any]]:
        with self._lock:
            doc = self._snapshots[self.current_version].get(uri)
            return copy.deepcopy(doc) if doc is not None else None

    def get_snapshot_resource(
        self, version: SnapshotVersion, uri: str
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            doc = self._snapshots.get(version, {}).get(uri)
            return copy.deepcopy(doc) if doc is not None else None

    def get_committed_delta(
        self, since_version: SnapshotVersion, keys: list[ResourceKey]
    ) -> dict[str, Any]:
        with self._lock:
            old_snap = self._snapshots.get(since_version, {})
            new_snap = self._snapshots.get(self.current_version, {})
            uris = sorted({k.resource for k in keys if k.adapter == self.name})
            delta: dict[str, Any] = {}
            for uri in uris:
                old_doc = old_snap.get(uri, {})
                new_doc = new_snap.get(uri, {})
                if old_doc != new_doc:
                    old_flat = _flatten_paths(old_doc)
                    new_flat = _flatten_paths(new_doc)
                    changed_fields = {
                        f: {"before": old_flat.get(f), "after": new_flat.get(f)}
                        for f in sorted(set(old_flat) | set(new_flat))
                        if old_flat.get(f) != new_flat.get(f)
                    }
                    delta[uri] = {"changed_fields": changed_fields}
            return delta

    def validate_and_apply(
        self,
        txn_id: TxnId,
        ops: list[WriteOp],
        commit_version: SnapshotVersion,
    ) -> None:
        with self._lock:
            next_snap = copy.deepcopy(self._snapshots[self.current_version])
            for op in ops:
                idem = op.payload.get("idempotency_key") if isinstance(op.payload, dict) else None
                if idem and idem in self._idempotency_keys:
                    continue
                uri = op.key.resource
                if op.kind == WriteOpKind.HTTP_MUTATION:
                    body = op.metadata.get("merged_body", op.payload["body"])
                    next_snap[uri] = copy.deepcopy(body)
                elif op.kind == WriteOpKind.SET:
                    doc = next_snap.setdefault(uri, {})
                    _set_nested(doc, op.payload["field_path"], copy.deepcopy(op.payload["value"]))
                elif op.kind == WriteOpKind.ADD_DELTA:
                    doc = next_snap.setdefault(uri, {})
                    fp = op.payload["field_path"]
                    cur = _get_nested(doc, fp) or 0
                    _set_nested(doc, fp, cur + op.payload["delta"])
                elif op.kind == WriteOpKind.SET_INSERT:
                    doc = next_snap.setdefault(uri, {})
                    fp = op.payload["field_path"]
                    cur = _get_nested(doc, fp)
                    items = list(cur) if isinstance(cur, list) else []
                    elem = op.payload["element"]
                    if elem not in items:
                        items.append(elem)
                    _set_nested(doc, fp, items)
                if idem:
                    self._idempotency_keys.add(idem)

            self.current_version = commit_version
            self._snapshots[commit_version] = next_snap
            self._cleanup_txn(txn_id)

    def rollback(self, txn_id: TxnId) -> None:
        with self._lock:
            touched_uris = sorted(self._txn_touched_uris.pop(txn_id, set()))
            for uri in touched_uris:
                for hook in self._compensations.get(uri, []):
                    hook(txn_id, uri)
                    self.compensation_log.append((txn_id, uri))
            self._cleanup_txn(txn_id)

    def _cleanup_txn(self, txn_id: TxnId) -> None:
        self._txn_overlays.pop(txn_id, None)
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

    def current_state_hash(self) -> str:
        with self._lock:
            snap = self._snapshots[self.current_version]
            serialized = json.dumps(snap, sort_keys=True, default=str)
            return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
