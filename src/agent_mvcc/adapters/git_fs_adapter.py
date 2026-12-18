"""Filesystem / Git StateAdapter with copy-on-write overlays and Python AST extraction."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Optional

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


def extract_python_symbols(source: str) -> dict[str, str]:
    """Extract top-level Python AST symbols mapped to their exact source segments."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    symbols: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key = f"def:{node.name}"
        elif isinstance(node, ast.ClassDef):
            key = f"class:{node.name}"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            key = f"import:{ast.unparse(node)}"
        elif isinstance(node, ast.Assign) and node.targets:
            target = node.targets[0]
            name = target.id if isinstance(target, ast.Name) else ast.unparse(target)
            key = f"var:{name}"
        elif isinstance(node, ast.AnnAssign):
            name = node.target.id if isinstance(node.target, ast.Name) else ast.unparse(node.target)
            key = f"var:{name}"
        else:
            key = f"stmt:{node.lineno}"
        start = max(0, (node.lineno or 1) - 1)
        end = node.end_lineno or (start + 1)
        symbols[key] = "".join(lines[start:end])
    return symbols


class GitFSAdapter(StateAdapter):
    """Copy-on-write filesystem and optional Git repository state adapter."""

    def __init__(
        self,
        base_dir: str | Path,
        name: str = "git_fs",
        use_git: bool = False,
    ) -> None:
        self.name = name
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.use_git = use_git
        self.current_version: SnapshotVersion = SnapshotVersion(0)
        self._lock = threading.RLock()
        self._snapshots: dict[SnapshotVersion, dict[str, str]] = {
            SnapshotVersion(0): self._scan_base_dir()
        }
        self._txn_overlays: dict[TxnId, Path] = {}
        self._staged_ops: dict[TxnId, list[WriteOp]] = {}

        if self.use_git and not (self.base_dir / ".git").exists():
            self._init_git_repo()

    def _init_git_repo(self) -> None:
        subprocess.run(["git", "init"], cwd=self.base_dir, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.name", "AgentMVCC"],
            cwd=self.base_dir,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.email", "mvcc@localhost"],
            cwd=self.base_dir,
            check=True,
            capture_output=True,
        )
        if self._snapshots[SnapshotVersion(0)]:
            subprocess.run(["git", "add", "-A"], cwd=self.base_dir, check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", "v0 initial snapshot"],
                cwd=self.base_dir,
                check=True,
                capture_output=True,
            )

    def _scan_base_dir(self) -> dict[str, str]:
        files: dict[str, str] = {}
        for p in sorted(self.base_dir.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                rel = p.relative_to(self.base_dir).as_posix()
                files[rel] = p.read_text(encoding="utf-8")
        return files

    def seed_file(self, rel_path: str, content: str) -> None:
        """Seed a file at the current base version before starting transactions."""
        with self._lock:
            target = self.base_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            self._snapshots[self.current_version][rel_path] = content
            if self.use_git:
                subprocess.run(["git", "add", rel_path], cwd=self.base_dir, check=True, capture_output=True)
                subprocess.run(
                    ["git", "commit", "-m", f"seed {rel_path}"],
                    cwd=self.base_dir,
                    check=False,
                    capture_output=True,
                )

    def begin_txn(self, txn_id: TxnId, snapshot_version: SnapshotVersion) -> None:
        with self._lock:
            overlay = Path(tempfile.mkdtemp(prefix=f"mvcc_fs_{txn_id}_"))
            snap = self._snapshots.get(snapshot_version, self._snapshots[self.current_version])
            for rel_path, content in snap.items():
                dest = overlay / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            self._txn_overlays[txn_id] = overlay
            self._staged_ops[txn_id] = []

    def read_file(
        self,
        txn: Transaction,
        rel_path: str,
        symbol: Optional[str] = None,
    ) -> str:
        """Read a file from the txn's isolated overlay and record ReadSet."""
        overlay = self._txn_overlays[txn.txn_id]
        content = (overlay / rel_path).read_text(encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        txn.read_set.add(
            ResourceKey(adapter=self.name, resource=rel_path, subkey=symbol),
            txn.start_ts,
            value_digest=digest,
        )
        return content

    def write_file(self, txn: Transaction, rel_path: str, content: str) -> None:
        """Write a file inside the txn overlay and extract AST symbol-level WriteOps for .py."""
        overlay = self._txn_overlays[txn.txn_id]
        dest = overlay / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

        base_snap = self._snapshots.get(txn.start_ts, {})
        base_content = base_snap.get(rel_path, "")

        if rel_path.endswith(".py"):
            try:
                base_syms = extract_python_symbols(base_content) if base_content.strip() else {}
                new_syms = extract_python_symbols(content)
                all_sym_names = sorted(set(base_syms.keys()) | set(new_syms.keys()))
                changed = [
                    s for s in all_sym_names if base_syms.get(s) != new_syms.get(s)
                ]
                if changed:
                    for idx, sym in enumerate(changed):
                        op = WriteOp(
                            key=ResourceKey(adapter=self.name, resource=rel_path, subkey=sym),
                            kind=WriteOpKind.AST_PATCH,
                            payload={
                                "rel_path": rel_path,
                                "base_content": base_content,
                                "new_content": content,
                                "symbol": sym,
                                "changed_symbols": changed,
                            },
                            base_version=txn.start_ts,
                            metadata={"primary": idx == 0},
                        )
                        txn.write_set.add(op)
                        self.stage_write(txn.txn_id, op)
                    # Register a file-level shadow write key so SI/OCC/SSI detect whole-file ww conflicts
                    file_shadow = WriteOp(
                        key=ResourceKey(adapter=self.name, resource=rel_path, subkey=None),
                        kind=WriteOpKind.AST_PATCH,
                        payload={
                            "rel_path": rel_path,
                            "base_content": base_content,
                            "new_content": content,
                            "changed_symbols": changed,
                        },
                        base_version=txn.start_ts,
                        metadata={"primary": False, "shadow": True},
                    )
                    txn.write_set.add(file_shadow)
                    self.stage_write(txn.txn_id, file_shadow)
                    return
            except SyntaxError:
                pass

        op = WriteOp(
            key=ResourceKey(adapter=self.name, resource=rel_path, subkey=None),
            kind=WriteOpKind.SET,
            payload={"rel_path": rel_path, "base_content": base_content, "content": content},
            base_version=txn.start_ts,
        )
        txn.write_set.add(op)
        self.stage_write(txn.txn_id, op)

    def stage_write(self, txn_id: TxnId, op: WriteOp) -> None:
        with self._lock:
            self._staged_ops.setdefault(txn_id, []).append(op)

    def get_committed_file(self, rel_path: str) -> Optional[str]:
        with self._lock:
            return self._snapshots[self.current_version].get(rel_path)

    def get_snapshot_file(self, version: SnapshotVersion, rel_path: str) -> Optional[str]:
        with self._lock:
            return self._snapshots.get(version, {}).get(rel_path)

    def get_committed_delta(
        self, since_version: SnapshotVersion, keys: list[ResourceKey]
    ) -> dict[str, Any]:
        with self._lock:
            old_snap = self._snapshots.get(since_version, {})
            new_snap = self._snapshots.get(self.current_version, {})
            rel_paths = sorted({k.resource for k in keys if k.adapter == self.name})
            delta: dict[str, Any] = {}
            for rp in rel_paths:
                old_c = old_snap.get(rp, "")
                new_c = new_snap.get(rp, "")
                if old_c == new_c:
                    continue
                if rp.endswith(".py"):
                    try:
                        old_s = extract_python_symbols(old_c) if old_c.strip() else {}
                        new_s = extract_python_symbols(new_c) if new_c.strip() else {}
                        changed_syms = {
                            s: {"before": old_s.get(s), "after": new_s.get(s)}
                            for s in sorted(set(old_s) | set(new_s))
                            if old_s.get(s) != new_s.get(s)
                        }
                        delta[rp] = {"changed_symbols": changed_syms}
                        continue
                    except SyntaxError:
                        pass
                delta[rp] = {"before": old_c, "after": new_c}
            return delta

    def validate_and_apply(
        self,
        txn_id: TxnId,
        ops: list[WriteOp],
        commit_version: SnapshotVersion,
    ) -> None:
        with self._lock:
            next_snap = dict(self._snapshots[self.current_version])
            # Deduplicate per file path (keeping the final/merged content)
            file_updates: dict[str, str] = {}
            for op in ops:
                if op.kind == WriteOpKind.AST_PATCH:
                    if op.metadata.get("merged_content") is not None:
                        file_updates[op.key.resource] = op.metadata["merged_content"]
                    elif op.metadata.get("primary", True):
                        file_updates[op.key.resource] = op.payload["new_content"]
                elif op.kind == WriteOpKind.SET:
                    file_updates[op.key.resource] = op.payload["content"]

            for rel_path, content in file_updates.items():
                dest = self.base_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
                next_snap[rel_path] = content

            self.current_version = commit_version
            self._snapshots[commit_version] = next_snap

            if self.use_git and file_updates:
                subprocess.run(["git", "add", "-A"], cwd=self.base_dir, check=True, capture_output=True)
                subprocess.run(
                    ["git", "commit", "-m", f"v{commit_version} txn {txn_id}"],
                    cwd=self.base_dir,
                    check=False,
                    capture_output=True,
                )

            self._cleanup_txn(txn_id)

    def rollback(self, txn_id: TxnId) -> None:
        with self._lock:
            self._cleanup_txn(txn_id)

    def _cleanup_txn(self, txn_id: TxnId) -> None:
        overlay = self._txn_overlays.pop(txn_id, None)
        if overlay is not None and overlay.exists():
            shutil.rmtree(overlay, ignore_errors=True)
        self._staged_ops.pop(txn_id, None)

    def restore_version(self, version: SnapshotVersion) -> None:
        with self._lock:
            candidates = [v for v in self._snapshots if v <= version]
            if not candidates:
                return
            target = max(candidates)
            for v in [k for k in self._snapshots if k > target]:
                del self._snapshots[v]
            snap = self._snapshots[target]
            # Remove files not in snap
            for p in list(self.base_dir.rglob("*")):
                if p.is_file() and ".git" not in p.parts:
                    rel = p.relative_to(self.base_dir).as_posix()
                    if rel not in snap:
                        p.unlink(missing_ok=True)
            for rel, content in snap.items():
                dest = self.base_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            self.current_version = target

    def current_state_hash(self) -> str:
        with self._lock:
            snap = self._snapshots[self.current_version]
            serialized = json.dumps(snap, sort_keys=True)
            return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
