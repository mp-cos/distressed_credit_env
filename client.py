"""EnvClient subclass for the distressed credit environment.

Provides WebSocket-based communication with the environment server,
plus convenience methods for recovery analysis and heuristic strategies.
"""

from __future__ import annotations

from typing import Any, Dict

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient

from distressed_credit_env.models import (
    NegotiationAction,
    NegotiationObservation,
    NegotiationState,
)


class DistressedCreditEnvClient(
    EnvClient[NegotiationAction, NegotiationObservation, NegotiationState]
):
    """Client for interacting with the distressed credit environment server.

    Usage:
        >>> with DistressedCreditEnvClient(base_url="ws://localhost:8000") as client:
        ...     result = client.reset(seed=42)
        ...     while not result.done:
        ...         action = NegotiationAction(action_type="REJECT_PLAN")
        ...         result = client.step(action)
    """

    def _step_payload(self, action: NegotiationAction) -> Dict[str, Any]:
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[NegotiationObservation]:
        obs_data = payload.get("observation", payload)
        obs = NegotiationObservation(**obs_data)
        return StepResult(
            observation=obs,
            reward=payload.get("reward"),
            done=payload.get("done", obs.done),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> NegotiationState:
        return NegotiationState(**payload)

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    @staticmethod
    def get_recovery_summary(obs: NegotiationObservation) -> dict:
        """Return a human-readable summary of the current negotiation status.

        Args:
            obs: The latest observation from the environment.

        Returns:
            Dictionary with formatted strings for display.
        """
        baseline_recovery = min(obs.liquidation_value / obs.unsecured_face_value, 0.5)

        status = "In Progress"
        if obs.plan_confirmed:
            status = "Plan Confirmed"
        elif obs.liquidation_ordered:
            status = "Liquidation Ordered"
        elif obs.negotiation_failed:
            status = "Negotiation Failed"

        return {
            "status": status,
            "round": f"{obs.round_number}/10",
            "days_in_bankruptcy": obs.days_in_bankruptcy,
            "exclusivity": "Active" if obs.exclusivity_remaining else "Expired",
            "secured_lender_stance": obs.secured_lender_stance,
            "court_hearing": "Scheduled" if obs.court_hearing_scheduled else "None",
            "capital_structure": {
                "secured_debt": f"${obs.secured_face_value:.1f}M",
                "unsecured_notes": f"${obs.unsecured_face_value:.1f}M",
                "junior_claims": f"${obs.junior_claims:.1f}M",
            },
            "financials": {
                "revenue": f"${obs.revenue:.1f}M",
                "ebitda": f"${obs.ebitda:.1f}M",
                "reorg_value": f"${obs.reorganization_value:.1f}M",
                "liquidation_value": f"${obs.liquidation_value:.1f}M",
            },
            "current_plan": {
                "unsecured_cash": f"${obs.debtor_plan_unsecured_cash:.1f}M",
                "unsecured_equity": f"{obs.debtor_plan_unsecured_equity_pct:.1%}",
                "junior_cash": f"${obs.debtor_plan_junior_cash:.1f}M",
                "equity_retention": f"{obs.debtor_plan_equity_retention:.1%}",
            },
            "implied_recovery": {
                "unsecured": f"{obs.implied_unsecured_recovery:.1%}",
                "junior": f"{obs.implied_junior_recovery:.1%}",
                "liquidation_baseline": f"{baseline_recovery:.1%}",
                "above_baseline": obs.implied_unsecured_recovery > baseline_recovery,
            },
        }

    @staticmethod
    def suggest_counter_proposal(obs: NegotiationObservation) -> dict:
        """Suggest a counter-proposal using a greedy 'maximize equity' heuristic.

        Strategy: ask for zero cash and maximum equity — the idea is that equity
        in the reorganized company will be worth more than cash if the company
        recovers. This is the classic fulcrum-security play.

        Args:
            obs: The latest observation from the environment.

        Returns:
            Dictionary suitable for NegotiationAction.counter_proposal.
        """
        current_equity_ask = obs.debtor_plan_unsecured_equity_pct
        return {
            "unsecured_cash_ask": 0.0,
            "unsecured_equity_ask": min(0.85, current_equity_ask * 1.15),
            "junior_cash_ask": 0.0,
            "equity_wipeout": 1.0,
        }
