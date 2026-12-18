"""Cost-aware tier selector and token-savings estimator."""

from __future__ import annotations

from dataclasses import dataclass

from agent_mvcc.core.types import ResolutionTier


@dataclass
class CostConfig:
    """Parameters governing cost-aware conflict resolution escalation."""

    full_replay_tokens_per_step: int = 800
    tier1_token_cost: int = 0
    tier2_token_cost: int = 0
    max_replan_token_budget: int = 4000


class CostModel:
    """Estimates full-abort trajectory replay cost vs. tiered conflict resolution cost."""

    def __init__(self, config: CostConfig | None = None) -> None:
        self.config = config or CostConfig()

    def estimate_full_replay_tokens(self, num_reads: int, num_writes: int) -> int:
        """Estimate tokens wasted if a transaction aborts and replays its trajectory."""
        steps = max(1, num_reads + num_writes)
        return steps * self.config.full_replay_tokens_per_step

    def estimate_tokens_saved(
        self,
        tier: ResolutionTier,
        num_reads: int,
        num_writes: int,
        replan_tokens_used: int = 0,
    ) -> int:
        """Estimate tokens saved relative to a full-trajectory abort and replay."""
        full_cost = self.estimate_full_replay_tokens(num_reads, num_writes)
        if tier in (ResolutionTier.TIER1_COMMUTATIVE, ResolutionTier.TIER2_REBASE):
            return full_cost
        if tier == ResolutionTier.TIER3_REPLAN:
            return max(0, full_cost - replan_tokens_used)
        return 0
