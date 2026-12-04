"""Debate orchestration, evidence ledger, and termination logic."""

from cstl.debate.debate_controller import DebateController
from cstl.debate.evidence_ledger import EvidenceLedgerManager
from cstl.debate.termination import should_terminate

__all__ = [
    "DebateController",
    "EvidenceLedgerManager",
    "should_terminate",
]
