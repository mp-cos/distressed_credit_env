"""Pydantic models for the distressed credit RL environment.

These models define the Action, Observation, and State types that form the
OpenEnv interface contract. They are serialized over the wire between the
EnvClient and the Environment server.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

from openenv.core.env_server.types import Action, Observation, State


class NegotiationAction(Action):
    """An action taken by the Ad Hoc Committee of Senior Unsecured Noteholders.

    The committee can accept the debtor's plan, reject it, make a counter-proposal,
    request additional information, file a formal objection with the court, or
    seek to file an alternative plan of reorganization.
    """

    action_type: Literal[
        "COUNTER_PROPOSAL",
        "ACCEPT_PLAN",
        "REJECT_PLAN",
        "REQUEST_INFORMATION",
        "FILE_OBJECTION",
        "SEEK_ALTERNATIVE_PLAN",
    ]

    counter_proposal: Optional[Dict[str, float]] = None
    """Used when action_type is COUNTER_PROPOSAL.
    Keys: unsecured_cash_ask (float, $M), unsecured_equity_ask (float, 0-1),
          junior_cash_ask (float, $M), equity_wipeout (bool as 0/1)."""

    objection_basis: Optional[str] = None
    """Legal basis for objection. Used when action_type is FILE_OBJECTION.
    Examples: 'unfair_discrimination', 'not_fair_and_equitable', 'bad_faith'."""

    information_request: Optional[str] = None
    """Description of information sought. Used when action_type is REQUEST_INFORMATION.
    Examples: 'liquidation_analysis', 'management_projections', 'comparable_transactions'."""


class NegotiationObservation(Observation):
    """What the agent observes after each negotiation round.

    Contains public information about the company, the current debtor plan,
    implied recovery rates, and procedural status. This is intentionally
    incomplete — the agent does not observe the debtor's private reservation
    values or other creditors' internal deliberations.
    """

    round_number: int
    days_in_bankruptcy: int
    exclusivity_remaining: bool

    # Capital structure (public information from petition filings)
    secured_face_value: float
    unsecured_face_value: float
    junior_claims: float

    # Company financials (public information from disclosure statement)
    revenue: float
    ebitda: float
    reorganization_value: float
    liquidation_value: float

    # Current debtor plan terms
    debtor_plan_unsecured_cash: float
    debtor_plan_unsecured_equity_pct: float
    debtor_plan_junior_cash: float
    debtor_plan_equity_retention: float

    # Implied recovery rates under the current debtor plan
    implied_unsecured_recovery: float
    implied_junior_recovery: float

    # Other stakeholder positions
    secured_lender_stance: str

    # Court/procedural status
    court_hearing_scheduled: bool

    # Episode terminal flags
    plan_confirmed: bool = False
    liquidation_ordered: bool = False
    negotiation_failed: bool = False


class NegotiationState(State):
    """Internal environment state tracked across the episode.

    This extends the OpenEnv State base class which provides episode_id
    and step_count fields.
    """

    scenario_seed: int = 0
    total_rounds: int = 10
    current_round: int = 0
    final_recovery_rate: Optional[float] = None
    outcome: Optional[str] = None  # "CONFIRMED", "LIQUIDATED", "FAILED"
