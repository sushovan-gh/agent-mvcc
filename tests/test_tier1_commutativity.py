"""Tests for Tier 1 algebraic commutativity resolution (zero abort, zero replan tokens)."""

from agent_mvcc.adapters.rest_mcp_adapter import RestMCPAdapter
from agent_mvcc.core.coordinator import TransactionCoordinator
from agent_mvcc.core.types import IsolationMode, ResolutionTier


def test_tier1_commutative_add_delta():
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    rest = RestMCPAdapter()
    rest.seed_resource("/metrics/downloads", {"count": 100})
    coord.register_adapter(rest)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")

    rest.get(t1, "/metrics/downloads", fields=["count"])
    rest.get(t2, "/metrics/downloads", fields=["count"])

    rest.increment(t1, "/metrics/downloads", "count", 15)
    rest.increment(t2, "/metrics/downloads", "count", 25)

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed and r1.resolution_tier == ResolutionTier.NONE
    assert r2.committed and r2.resolution_tier == ResolutionTier.TIER1_COMMUTATIVE
    assert r2.replan_tokens_used == 0
    assert r2.tokens_saved_estimate > 0
    assert rest.get_committed_resource("/metrics/downloads")["count"] == 140


def test_tier1_commutative_set_insert():
    coord = TransactionCoordinator(mode=IsolationMode.AGENT_MVCC)
    rest = RestMCPAdapter()
    rest.seed_resource("/prs/101", {"labels": ["triage"]})
    coord.register_adapter(rest)

    t1 = coord.begin("agent_1")
    t2 = coord.begin("agent_2")

    rest.get(t1, "/prs/101", fields=["labels"])
    rest.get(t2, "/prs/101", fields=["labels"])

    rest.add_to_set(t1, "/prs/101", "labels", "backend")
    rest.add_to_set(t2, "/prs/101", "labels", "security")

    r1 = coord.commit(t1)
    r2 = coord.commit(t2)

    assert r1.committed
    assert r2.committed and r2.resolution_tier == ResolutionTier.TIER1_COMMUTATIVE
    assert r2.replan_tokens_used == 0
    labels = set(rest.get_committed_resource("/prs/101")["labels"])
    assert labels == {"triage", "backend", "security"}
