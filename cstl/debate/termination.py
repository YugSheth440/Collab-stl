"""Bounded termination helpers for the C-STL debate loop."""

from __future__ import annotations

from cstl.config import DebateConfig
from cstl.schemas import ChallengeResponse


def should_terminate(
    completed_rounds: int,
    config: DebateConfig,
    last_challenge: ChallengeResponse | None = None,
) -> bool:
    """Return True when the debate must stop at or before max_rounds."""
    if completed_rounds >= config.max_rounds:
        return True
    if config.allow_early_stop and last_challenge is not None:
        if last_challenge.agrees_with_target and not last_challenge.challenges:
            return True
    return False
