"""Dispatcher helpers for running AXIS Phase 05.1 agent evaluations."""

from __future__ import annotations

from typing import Any, Callable

from app.evaluation.evaluators import (
    evaluate_analytics,
    evaluate_data_processing,
    evaluate_data_understanding,
    evaluate_prediction,
    evaluate_reporting,
    evaluate_research,
    evaluate_visualization,
)
from app.evaluation.models import AgentEvaluationResult

AGENT_EVALUATORS: dict[str, Callable[..., AgentEvaluationResult]] = {
    "data_understanding": evaluate_data_understanding,
    "data_processing": evaluate_data_processing,
    "analytics": evaluate_analytics,
    "prediction": evaluate_prediction,
    "visualization": evaluate_visualization,
    "research": evaluate_research,
    "reporting": evaluate_reporting,
}


def evaluate_agent_output(
    agent_name: str,
    output: Any,
    **kwargs: Any,
) -> AgentEvaluationResult:
    """Evaluate a single agent output using its registered deterministic evaluator."""

    if agent_name not in AGENT_EVALUATORS:
        raise ValueError(f"Unsupported agent name for evaluation: '{agent_name}'.")

    return AGENT_EVALUATORS[agent_name](output, **kwargs)


def evaluate_workflow_agents(
    agent_outputs: dict[str, Any],
    *,
    options: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate multiple agent outputs and compute a transparent aggregate summary
    directly from total passed / total checks.
    """

    results: dict[str, AgentEvaluationResult] = {}
    opts = options or {}

    for agent_name, output in agent_outputs.items():
        if agent_name not in AGENT_EVALUATORS:
            continue
        results[agent_name] = evaluate_agent_output(
            agent_name,
            output,
            **opts.get(agent_name, {}),
        )

    total_checks = sum(r.total_checks for r in results.values())
    passed_checks = sum(r.passed_checks for r in results.values())
    failed_checks = sum(r.failed_checks for r in results.values())

    return {
        "agent_results": results,
        "total_agents_evaluated": len(results),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "overall_score": round(passed_checks / total_checks, 4) if total_checks > 0 else 0.0,
    }
