# AgentMVCC Architecture

## 1. System Overview

AgentMVCC introduces a lightweight transactional coordination layer between parallel tool-calling agents and heterogeneous stateful backends. Every agent executes within an explicit `Transaction` bound to a consistent `SnapshotVersion` (`start_ts`), while adapters automatically extract fine-grained `ReadSet` and `WriteSet` footprints.

```
Parallel Agents (2..N)
        |
        v
+-------------------------------------------------------------+
|                   TransactionCoordinator                    |
|  - Monotonic SnapshotVersion allocator                      |
|  - Dependency Serialization Graph (SSIGraph: ww, wr, rw)    |
|  - Atomic cross-adapter commit / version restore            |
|  - Cost-Aware 3-Tier Conflict Resolver                      |
|      Tier 1: Algebraic Commutativity (0 tokens)             |
|      Tier 2: Deterministic AST / SQL / JSON Rebase (0 tok)  |
|      Tier 3: Minimal-Context Re-plan (delta-only callback)  |
+-------------------------------------------------------------+
        |                      |                      |
        v                      v                      v
+---------------+    +-------------------+    +---------------+
| DuckDBSQL     |    | GitFSAdapter      |    | RestMCPAdapter|
| - sqlglot R/W |    | - CoW overlays    |    | - Versioned   |
| - Snapshot DB |    | - Python AST sym  |    |   JSON + ETag |
| - SQL rebase  |    | - Optional Git    |    | - Idempotency |
+---------------+    +-------------------+    +---------------+
```

## 2. Resource Identification & Overlap Semantics

Every read and write is represented as a `ResourceKey(adapter, resource, subkey, predicate)`:

- **SQL**: `resource` = table name, `subkey` = column name (or `None` for `*`/aggregates), `predicate` = normalized `WHERE` clause extracted via `sqlglot`. Disjoint equality predicates on the same column (e.g., `id = 1` vs `id = 2`) do not spuriously collide, while aggregate/predicate reads conservatively overlap row writes to catch write skew and phantoms.
- **Git/FS**: `resource` = repository-relative file path, `subkey` = top-level Python AST symbol (`def:fn`, `class:Cls`, `import:...`, `var:...`) extracted via Python's `ast` module.
- **REST/MCP**: `resource` = endpoint URI, `subkey` = hierarchical JSON dot-path (e.g., `budget.spent`). Prefix overlap ensures parent/child mutations are detected.

## 3. Serializable Snapshot Isolation (SSI)

`SSIGraph` maintains directed `ww`, `wr`, and `rw` (anti-dependency) edges across active and committed transactions:

- An edge `T1 --rw--> T2` indicates that `T1` read a version of resource `x` that `T2` subsequently overwrote, requiring `T1` to precede `T2` in any equivalent serial schedule.
- On commit, `TransactionCoordinator` records outgoing and incoming `rw` edges against concurrent committed and active transactions, checking both explicit directed cycles (`detect_cycle`) and Cahill/Fekete dangerous structures (`in_conflict` and `out_conflict` through a committed pivot).
- Non-cyclic `rw` anti-dependencies (e.g., `T1` reads `A` and writes `B`, `T2` writes `A`) commit cleanly under `SSI`, avoiding the false aborts produced by standard `OCC`.
- Aborted transactions have their incident edges removed from `SSIGraph` to prevent cascading false aborts.

## 4. Cost-Aware 3-Tier Conflict Resolution

When `IsolationMode.AGENT_MVCC` detects a conflict at commit time, it escalates strictly from lowest to highest cost:

1. **Tier 1 — Algebraic Commutativity (`CommutativityChecker`)**:
   - Applies when conflicting writes on the same resource commute (`ADD_DELTA` + `ADD_DELTA`, `SET_INSERT` + `SET_INSERT`, or disjoint subkeys).
   - Zero LLM token cost; verified against global and per-transaction invariants before commit.
2. **Tier 2 — Deterministic Structural Rebase (`DeterministicRebaser`)**:
   - **Python AST**: 3-way top-level symbol merge; succeeds if concurrent edits touch disjoint symbols and `ast.parse` validates the merged module.
   - **SQL**: Re-evaluates relative self-referencing `UPDATE` statements (e.g., `balance = balance - 40`) and non-conflicting `INSERT`s against a scratch clone of the latest committed DuckDB snapshot, verifying post-condition `invariant_sql` checks. Hardcoded stale literal overwrites are rejected and escalated.
   - **REST/JSON**: Recursive 3-way structural JSON merge for non-overlapping subtrees.
3. **Tier 3 — Minimal-Context Re-plan (`MinimalReplanGenerator`)**:
   - Triggered for true multi-object `WRITE_SKEW` cycles, overlapping edits to the same AST symbol or JSON leaf, or invariant failures.
   - Queries each involved adapter's `get_committed_delta(start_ts, conflicting_keys)` to build a `MinimalReplanContext` containing only the changed symbols/rows/fields and violated invariants.
   - Enforces `CostConfig.max_replan_token_budget`, invokes `ReplanCallback`, and re-validates returned `WriteOp`s against all invariants before atomic commit.

## 5. Cross-State Atomicity

Multi-adapter commits snapshot `prev_version`, apply staged writes across all mutated adapters at `prev_version + 1`, and evaluate all global and transaction-scoped invariants. If any adapter fails or any invariant returns `False`, `restore_version(prev_version)` reverts all applied adapters and `rollback(txn_id)` executes registered REST/MCP compensation hooks.
