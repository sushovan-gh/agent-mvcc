# AgentMVCC

**Serializable Multi-Agent Concurrency Control and Cost-Aware Semantic Conflict Resolution Across Heterogeneous Tool State**

AgentMVCC is a lightweight transactional runtime that prevents silent lost updates and cross-state write-skew anomalies when parallel tool-using agents mutate shared **SQL (DuckDB)**, **Git/filesystem**, and **REST/MCP** backends—without suffering the token-burning abort loops of classical OCC and SSI.

## Architecture

```text
Parallel Tool-Using Agents (2..N)
        |
        v
+-------------------------------------------------------------------+
|                      TransactionCoordinator                       |
|  - Monotonic SnapshotVersion allocator                            |
|  - Cross-state Dependency Serialization Graph (ww, wr, rw)        |
|  - Atomic multi-adapter commit & version rollback                 |
|  - Cost-Aware 3-Tier Semantic Conflict Resolver                   |
|      Tier 1: Algebraic Commutativity (0 tokens)                   |
|      Tier 2: Deterministic AST / SQL / JSON Rebase (0 tokens)     |
|      Tier 3: Minimal-Context Delta Re-plan (budget-bounded)       |
+-------------------------------------------------------------------+
        |                        |                        |
        v                        v                        v
+----------------+     +-------------------+     +------------------+
| DuckDBSQL      |     | GitFSAdapter      |     | RestMCPAdapter   |
| - sqlglot AST  |     | - CoW overlays    |     | - Versioned JSON |
| - Snapshot DB  |     | - Python AST sym  |     | - ETags + idemp. |
| - SQL rebase   |     | - 3-way AST merge |     | - Compensations  |
+----------------+     +-------------------+     +------------------+
```

### Isolation Modes

| Mode | Lost Updates (`ww`) | Write Skew (`rw` cycle) | Conflict Strategy |
| :--- | :--- | :--- | :--- |
| `NO_CC` | Allowed | Allowed | None |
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

### Minimal Example

```python
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import IsolationMode

coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
sql = DuckDBSQLAdapter()
sql.initialize([
    "CREATE TABLE accounts (id INTEGER, balance INTEGER)",
    "INSERT INTO accounts VALUES (1, 100)",
])
rest = RestMCPAdapter()
rest.seed_resource("/telemetry/orders", {"count": 0})

coord.register_adapter(sql)
coord.register_adapter(rest)

txn = coord.begin("agent_1")
sql.query(txn, "SELECT balance FROM accounts WHERE id = 1")
sql.execute(txn, "UPDATE accounts SET balance = balance - 25 WHERE id = 1")
rest.increment(txn, "/telemetry/orders", "count", 1)
result = coord.commit(txn)
assert result.committed
```

## MultiAgent-CrossState-Bench Results

Measured across **120 concurrent cross-state workflows per sweep** (5 enterprise families, 3 deterministic seeds `42, 43, 44`) on an 8-core Intel Xeon Linux host (Python 3.12.14, DuckDB 2.0.1, `sqlglot` 30.41.0):

| Mode | Agents ($N$) | Silent Corruption (%) | Write Skew (%) | Throughput (txns/s) | Commit Rate (%) | Token Waste / Committed | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NO_CC` | 2 | 41.7 | 42.9 | 75.29 | 100.0 | 0.0 | 0.83 / 3.29 |
| `SI` | 2 | 0.0 | 42.9 | 71.88 | 100.0 | 1,133.3 | 0.21 / 2.45 |
| `OCC` | 2 | 0.0 | 0.0 | 68.74 | 100.0 | 2,000.0 | 0.18 / 1.98 |
| `SSI` | 2 | 0.0 | 0.0 | 68.07 | 100.0 | 1,866.7 | 0.23 / 2.01 |
| **`AGENT_MVCC`** | **2** | **0.0** | **0.0** | **74.00** | **100.0** | **46.1** | **1.24 / 5.31** |
| `NO_CC` | 8 | 58.3 | 78.6 | 77.27 | 100.0 | 0.0 | 1.53 / 11.36 |
| `SI` | 8 | 0.0 | 67.9 | 45.88 | 67.5 | 8,244.5 | 2.10 / 10.54 |
| `OCC` | 8 | 0.0 | 0.0 | 32.31 | 53.0 | 15,105.8 | 2.10 / 13.69 |
| `SSI` | 8 | 0.0 | 0.0 | 31.58 | 52.5 | 14,851.2 | 2.27 / 13.96 |
| **`AGENT_MVCC`** | **8** | **0.0** | **0.0** | **71.62** | **100.0** | **117.1** | **4.39 / 22.45** |
| `NO_CC` | 16 | 58.3 | 78.6 | 73.59 | 100.0 | 0.0 | 3.07 / 23.83 |
| `SI` | 16 | 0.0 | 69.6 | 37.57 | 56.4 | 11,692.1 | 6.73 / 24.36 |
| `OCC` | 16 | 0.0 | 0.0 | 22.06 | 37.4 | 25,134.6 | 6.50 / 42.57 |
| `SSI` | 16 | 0.0 | 0.0 | 21.88 | 38.3 | 23,750.7 | 7.20 / 43.42 |
| **`AGENT_MVCC`** | **16** | **0.0** | **0.0** | **68.36** | **100.0** | **175.1** | **11.11 / 48.24** |

### Highlights at $N = 16$ Parallel Agents
- **0.0% Silent Corruption** and **0.0% Write-Skew Violations** (vs. 58.3% corruption and 78.6% write skew under `NO_CC`, and 69.6% write skew under `SI`).
- **3.1x Higher Throughput** than classical `OCC` and `SSI` (68.36 vs. 22.06 and 21.88 txns/s) with **100.0% task completion** (vs. 37.4%–38.3%).
- **99.3% Reduction in Token Waste** per committed task (175.1 vs. 25,134.6 for `OCC` and 23,750.7 for `SSI`).

### Reproducing Benchmarks & Figures

```bash
./benchmarks/run_all.sh
```

Raw CSV/JSON outputs are written to `benchmarks/results/` and publication figures to `paper/figures/`.

## Research Paper

The full paper—*AgentMVCC: Serializable Multi-Agent Concurrency Control and Cost-Aware Semantic Conflict Resolution Across Heterogeneous Tool State*—is included in:
- LaTeX source: [`paper/main.tex`](paper/main.tex) and [`paper/references.bib`](paper/references.bib)
- Compiled PDF: [`paper/main.pdf`](paper/main.pdf)

## Repository Layout

- `src/agent_mvcc/core/`: Transaction primitives (`types.py`), Dependency Serialization Graph (`ssi_graph.py`), and `TransactionCoordinator` (`coordinator.py`).
- `src/agent_mvcc/adapters/`: Heterogeneous `StateAdapter` implementations (`sql_adapter.py`, `git_fs_adapter.py`, `rest_mcp_adapter.py`).
- `src/agent_mvcc/resolver/`: Cost-aware 3-tier resolver (`commutativity.py`, `rebase.py`, `replan.py`, `cost_model.py`).
- `benchmarks/`: `MultiAgent-CrossState-Bench` harness (`workloads.py`, `cross_state_bench.py`, `plot_results.py`, `run_all.sh`) and measured results.
- `paper/`: Research paper LaTeX source, bibliography, figures, and compiled PDF.
- `docs/ARCHITECTURE.md`: Architectural and protocol specification.
- `tests/`: Unit, anomaly, cross-state atomicity, tiered resolution, and multi-threaded stress tests.

## License

MIT License. See [`LICENSE`](LICENSE).

## Author

**Sushovan Mandal** — Independent Researcher

## Citation

If you use this repository in your work, please cite:

```bibtex
@misc{mandal2026agentmvcc,
  author       = {Sushovan Mandal},
  title        = {AgentMVCC: Serializable Multi-Agent Concurrency Control and Cost-Aware Semantic Conflict Resolution Across Heterogeneous Tool State},
  year         = {2026},
  howpublished = {\url{https://github.com/sushovan-gh/agent-mvcc}}
}
```
