from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.schemas.models import AgentStepLog


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AgentExecutionResult:
    output: Dict[str, Any]
    evidence: List[str] = field(default_factory=list)
    uncertainty_notes: str = ""
    input_summary: Dict[str, Any] = field(default_factory=dict)


class BaseDisasterAgent(ABC):
    """Contract for every specialized agent in the FLOODGUARD AI pipeline."""

    name: str
    step_order: int
    responsibility: str

    @abstractmethod
    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        """Execute deterministic/AI logic on shared orchestrator context."""

    def execute_with_trace(self, job_id: str, context: Dict[str, Any]) -> tuple[AgentExecutionResult, AgentStepLog]:
        started = _utc_iso()
        t0 = time.perf_counter()
        try:
            res = self.run(context)
            status = "completed"
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            completed = _utc_iso()
            log = AgentStepLog(
                id=f"agt-{uuid.uuid4().hex[:10]}",
                job_id=job_id,
                agent_name=self.name,
                step_order=self.step_order,
                status="failed",
                duration_ms=elapsed,
                input_summary={"responsibility": self.responsibility},
                output_summary={"error": str(exc)},
                evidence=[f"Agent execution raised {type(exc).__name__}: {exc}"],
                uncertainty_notes="Agent failed; downstream findings may be incomplete.",
                started_at=started,
                completed_at=completed,
            )
            raise RuntimeError(f"{self.name} failed: {exc}") from exc

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        completed = _utc_iso()
        log = AgentStepLog(
            id=f"agt-{uuid.uuid4().hex[:10]}",
            job_id=job_id,
            agent_name=self.name,
            step_order=self.step_order,
            status=status,
            duration_ms=elapsed,
            input_summary=res.input_summary,
            output_summary=res.output,
            evidence=res.evidence,
            uncertainty_notes=res.uncertainty_notes,
            started_at=started,
            completed_at=completed,
        )
        return res, log
