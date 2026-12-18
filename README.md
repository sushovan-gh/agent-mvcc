# AgentMVCC

**Serializable Multi-Agent Concurrency Control & Semantic Conflict Resolution Runtime**

AgentMVCC is a pluggable multi-version concurrency control (MVCC) and Serializable Snapshot Isolation (SSI) runtime for parallel tool-using software agents operating over heterogeneous shared state: SQL databases (DuckDB), Git/filesystem workspaces, and stateful REST/MCP APIs.

## Motivation

When multiple autonomous agents execute concurrently against shared databases, code repositories, and external APIs without transactional isolation, two failure modes emerge:

1. **Silent State Corruption**: Lost updates (read-modify-write overwrites) and write-skew anomalies (disjoint writes violating cross-row or cross-system invariants).
2. **Token-Burning Abort Loops**: Naive optimistic concurrency control (OCC) aborts on every read-write overlap, forcing agents to discard and replay multi-step trajectories even when conflicting edits commute or can be deterministically merged.

AgentMVCC combines Cahill/Fekete-style Serializable Snapshot Isolation (SSI) across heterogeneous backends with a **cost-aware 3-tier semantic conflict resolver**:

- **Tier 1 (Algebraic Commutativity)**: Zero-token deterministic merge for commutative operations (`ADD_DELTA`, `SET_INSERT`, disjoint subkeys).
- **Tier 2 (Deterministic Rebase)**: Zero-token structural rebase via Python AST 3-way symbol merge, relative SQL re-evaluation with invariant checks, and recursive JSON 3-way merge.
- **Tier 3 (Minimal-Context Re-plan)**: Compact delta extraction (`MinimalReplanContext`) delivering only the conflicting keys, committed deltas since `start_ts`, and violated invariants to a `ReplanCallback`, avoiding full-trajectory replay.

## Supported Isolation Modes

| Mode | Lost Updates | Write Skew | Conflict Resolution |
| :--- | :--- | :--- | :--- |
| `NO_CC` | Allowed (baseline) | Allowed (baseline) | None |
| `SI` | Prevented (FCW) | Allowed | Abort on `ww` |
| `OCC` | Prevented | Prevented (over-aborts non-cyclic `rw`) | Abort on `ww` / `rw` |
| `SSI` | Prevented | Prevented (`rw`-antidependency DSG) | Abort on `ww` / `rw` cycle |
| `AGENT_MVCC` | Prevented | Prevented (`rw`-antidependency DSG) | Tier 1 -> Tier 2 -> Tier 3 -> Abort |

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Package Layout

- `src/agent_mvcc/core/`: Strongly typed transaction primitives (`types.py`), Dependency Serialization Graph (`ssi_graph.py`), and `TransactionCoordinator` (`coordinator.py`).
- `src/agent_mvcc/adapters/`: Heterogeneous `StateAdapter` implementations for DuckDB SQL (`sql_adapter.py`), Git/filesystem with Python AST extraction (`git_fs_adapter.py`), and REST/MCP JSON resources (`rest_mcp_adapter.py`).
- `src/agent_mvcc/resolver/`: Cost-aware 3-tier resolution engine (`commutativity.py`, `rebase.py`, `replan.py`, `cost_model.py`).
- `docs/ARCHITECTURE.md`: Detailed architectural and protocol specification.
- `tests/`: Unit, anomaly, cross-state atomicity, tiered resolution, and multi-threaded stress tests.

## Author

Sushovan Mandal
