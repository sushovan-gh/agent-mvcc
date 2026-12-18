"""Heterogeneous state adapters for SQL, Git/FS, and REST/MCP APIs."""

from agent_mvcc.adapters.base import StateAdapter
from agent_mvcc.adapters.git_fs_adapter import GitFSAdapter
from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.adapters.sql_adapter import DuckDBSQLAdapter

__all__ = [
    "DuckDBSQLAdapter",
    "GitFSAdapter",
    "RestMCPAdapter",
    "StateAdapter",
]
