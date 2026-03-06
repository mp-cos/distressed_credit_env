"""Environment subclass for the distressed credit restructuring simulation.

Implements the full 10-round negotiation between the RL agent (Ad Hoc Committee
of Senior Unsecured Noteholders) and a rule-based Debtor AI opponent.
"""

from __future__ import annotations

import random
import uuid
from typing import Any, Optional

from openenv.core.env_server.interfaces import Environment

from distressed_credit_env.domain import (
    CapitalStructure,
    CompanyFinancials,
    PlanOfReorganization,
    generate_scenario,
)
from distressed_credit_env.domain import NegotiationState as DomainNegotiationState
from distressed_credit_env.models import (
    NegotiationAction,
    NegotiationObservation,
    NegotiationState,
)

MAX_ROUNDS = 10
DAYS_PER_ROUND = 30


class DistressedCreditEnv(
    Environment[NegotiationAction, NegotiationObservation, NegotiationState]
):
    """RL environment simulating a Chapter 11 restructuring negotiation.

    The agent plays the Ad Hoc Committee of Senior Unsecured Noteholders.
    The debtor is controlled by a rule-based AI that gradually improves offers
    under negotiating pressure.
    """

    def __init__(self) -> None:
        super().__init__()
        self._state = NegotiationState()
        self._capital: Optional[CapitalStructure] = None
        self._financials: Optional[CompanyFinancials] = None
        self._domain_state: Optional[DomainNegotiationState] = None
        self._rng: Optional[random.Random] = None
        self._done = False

        # Hidden debtor internals (not visible to agent)
        self._true_reorg_value: float = 0.0
        self._debtor_walk_away_unsecured_recovery: float = 0.40
        self._debtor_min_equity_retention: float = 0.10
        self._objections_used: int = 0
        self._max_objections: int = 2
        self._baseline_recovery: float = 0.0

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> NegotiationObservation:
        if seed is None:
            seed = random.randint(0, 2**31 - 1)

        self._rng = random.Random(seed)
        self._capital, self._financials = generate_scenario(seed)
        self._done = False
        self._objections_used = 0

        # Hidden debtor information: true reorg value is 5-15% higher than disclosed
        true_premium = self._rng.uniform(1.05, 1.15)
        self._true_reorg_value = self._financials.reorganization_value * true_premium

        # Baseline recovery = liquidation value / unsecured face value (capped at 0.5)
        self._baseline_recovery = min(
            self._financials.liquidation_value / self._capital.unsecured_face_value,
            0.5,
        )

        # Generate initial debtor plan: deliberately unfavorable to unsecured
        initial_plan = self._make_initial_debtor_plan()

        self._domain_state = DomainNegotiationState(
            round_number=1,
            debtor_position=initial_plan,
            committee_counter=PlanOfReorganization(),
            secured_lender_position="NEUTRAL",
            days_in_bankruptcy=DAYS_PER_ROUND,
            exclusivity_remaining=True,
            court_hearing_scheduled=False,
        )

        self._state = NegotiationState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            scenario_seed=seed,
            total_rounds=MAX_ROUNDS,
            current_round=1,
            final_recovery_rate=None,
            outcome=None,
        )

        return self._build_observation()

    def step(
        self,
        action: NegotiationAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> NegotiationObservation:
        if self._done:
            return self._build_observation()

        assert self._domain_state is not None
        assert self._capital is not None
        assert self._financials is not None

        handler = {
            "ACCEPT_PLAN": self._handle_accept,
            "REJECT_PLAN": self._handle_reject,
            "COUNTER_PROPOSAL": self._handle_counter_proposal,
            "FILE_OBJECTION": self._handle_file_objection,
            "REQUEST_INFORMATION": self._handle_request_information,
            "SEEK_ALTERNATIVE_PLAN": self._handle_seek_alternative_plan,
        }[action.action_type]

        obs = handler(action)
        self._state.step_count += 1
        return obs

    @property
    def state(self) -> NegotiationState:
        return self._state

    # ------------------------------------------------------------------
    # Public accessors for reward / verifier integration
    # ------------------------------------------------------------------

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def current_unsecured_recovery(self) -> float:
        """Current implied unsecured recovery rate under the debtor's plan."""
        if self._capital is None or self._domain_state is None:
            return 0.0
        return self._compute_current_unsecured_recovery()

    @property
    def baseline_recovery(self) -> float:
        """Liquidation-based baseline recovery for reward computation."""
        return self._baseline_recovery

    @property
    def current_round(self) -> int:
        """Current negotiation round number."""
        if self._domain_state is None:
            return 0
        return self._domain_state.round_number

    @property
    def exclusivity_remaining(self) -> bool:
        if self._domain_state is None:
            return True
        return self._domain_state.exclusivity_remaining

    @property
    def objections_used(self) -> int:
        return self._objections_used

    @property
    def max_objections(self) -> int:
        return self._max_objections

    @property
    def is_initialized(self) -> bool:
        return self._capital is not None and self._domain_state is not None

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _handle_accept(self, action: NegotiationAction) -> NegotiationObservation:
        """Agent accepts the current debtor plan."""
        assert self._domain_state is not None
        recovery = self._compute_current_unsecured_recovery()
        reward = self._compute_terminal_reward(recovery)
        self._terminate("CONFIRMED", recovery)
        return self._build_observation(
            plan_confirmed=True, reward=reward, done=True
        )

    def _handle_reject(self, action: NegotiationAction) -> NegotiationObservation:
        """Agent rejects without counter-proposal. Debtor improves slightly."""
        assert self._rng is not None
        self._advance_round()
        if self._done:
            return self._build_liquidation_observation()

        # Debtor makes a slightly improved counter-offer (5-10% better recovery)
        improvement = self._rng.uniform(0.05, 0.10)
        self._improve_debtor_offer(improvement)
        return self._build_observation()

    def _handle_counter_proposal(
        self, action: NegotiationAction
    ) -> NegotiationObservation:
        """Agent submits specific counter-proposal terms."""
        assert self._domain_state is not None
        assert self._capital is not None
        assert self._financials is not None
        assert self._rng is not None
        self._advance_round()
        if self._done:
            return self._build_liquidation_observation()

        cp = action.counter_proposal or {}
        asked_cash = cp.get("unsecured_cash_ask", 0.0)
        asked_equity = cp.get("unsecured_equity_ask", 0.0)

        # Compute what the agent is asking for as a recovery rate
        asked_value = asked_cash + asked_equity * self._financials.reorganization_value
        asked_recovery = asked_value / self._capital.unsecured_face_value

        # Check if within 15% of debtor's walk-away threshold
        if asked_recovery <= self._debtor_walk_away_unsecured_recovery * 1.15:
            # Debtor accepts the counter-proposal
            self._domain_state.debtor_position = PlanOfReorganization(
                secured_recovery_cash=self._capital.secured_face_value,
                secured_recovery_new_debt=0.0,
                unsecured_recovery_cash=asked_cash,
                unsecured_recovery_equity_pct=asked_equity,
                junior_recovery_cash=cp.get("junior_cash_ask", 0.0),
                equity_recovery_pct=0.0 if cp.get("equity_wipeout", 0) else 0.10,
            )
            recovery = self._compute_current_unsecured_recovery()
            reward = self._compute_terminal_reward(recovery)
            self._terminate("CONFIRMED", recovery)
            return self._build_observation(
                plan_confirmed=True, reward=reward, done=True
            )
        else:
            # Debtor counters with a compromise: meets halfway between current and ask
            current_recovery = self._compute_current_unsecured_recovery()
            compromise_pct = self._rng.uniform(0.3, 0.5)
            target_improvement = (asked_recovery - current_recovery) * compromise_pct
            self._improve_debtor_offer(max(target_improvement, 0.03))
            return self._build_observation()

    def _handle_file_objection(
        self, action: NegotiationAction
    ) -> NegotiationObservation:
        """Agent files formal objection. Improves debtor's next offer but costs a round."""
        assert self._domain_state is not None
        assert self._rng is not None
        self._advance_round()
        if self._done:
            return self._build_liquidation_observation()

        if self._objections_used >= self._max_objections:
            # Objection has no effect if already used twice
            return self._build_observation()

        self._objections_used += 1
        improvement = self._rng.uniform(0.08, 0.12)
        self._improve_debtor_offer(improvement)

        # Objections may shift secured lender stance
        if self._objections_used >= 2:
            self._domain_state.secured_lender_position = "SUPPORT"
        elif self._domain_state.secured_lender_position == "NEUTRAL":
            if self._rng.random() < 0.4:
                self._domain_state.secured_lender_position = "SUPPORT"

        return self._build_observation()

    def _handle_request_information(
        self, action: NegotiationAction
    ) -> NegotiationObservation:
        """Agent requests information. Reveals noisy hidden data, costs a round."""
        assert self._financials is not None
        assert self._rng is not None
        self._advance_round()
        if self._done:
            return self._build_liquidation_observation()

        # Information is revealed via the observation's liquidation_value field
        # with ±10% noise applied to the true value
        noise = self._rng.uniform(0.90, 1.10)
        self._financials = CompanyFinancials(
            revenue=self._financials.revenue,
            ebitda=self._financials.ebitda,
            capex=self._financials.capex,
            industry_ev_multiple=self._financials.industry_ev_multiple,
            liquidation_value=round(
                self._financials.liquidation_value * noise, 1
            ),
        )
        return self._build_observation()

    def _handle_seek_alternative_plan(
        self, action: NegotiationAction
    ) -> NegotiationObservation:
        """Agent seeks to file a competing plan."""
        assert self._domain_state is not None
        assert self._rng is not None
        self._advance_round()
        if self._done:
            return self._build_liquidation_observation()

        exclusivity_expired = self._domain_state.round_number > 6

        if not exclusivity_expired:
            # Cannot file alternative plan during exclusivity
            return self._build_observation()

        # 30% chance of success
        if self._rng.random() < 0.30:
            recovery = self._rng.uniform(0.55, 0.70)
            reward = self._compute_terminal_reward(recovery)
            self._terminate("CONFIRMED", recovery)
            return self._build_observation(
                plan_confirmed=True, reward=reward, done=True
            )

        # Failed — debtor retains control, minor improvement as concession
        self._improve_debtor_offer(self._rng.uniform(0.03, 0.06))
        return self._build_observation()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_initial_debtor_plan(self) -> PlanOfReorganization:
        """Generate the debtor's initial plan: unfavorable to unsecured (~20-30% recovery)."""
        assert self._capital is not None
        assert self._financials is not None
        assert self._rng is not None
        reorg_val = self._financials.reorganization_value
        unsecured_face = self._capital.unsecured_face_value

        # Secured gets paid in full (or close to it)
        secured_cash = min(self._capital.secured_face_value, reorg_val * 0.85)

        # Target unsecured recovery of 20-30%
        target_recovery = self._rng.uniform(0.20, 0.30)
        target_value = target_recovery * unsecured_face

        # Split between cash and equity
        equity_share = self._rng.uniform(0.05, 0.15)
        equity_value = equity_share * reorg_val
        cash_portion = max(target_value - equity_value, 0.0)

        # Equity retention for old shareholders: 20-30%
        equity_retention = self._rng.uniform(0.20, 0.30)

        # Junior gets minimal
        junior_cash = self._rng.uniform(0.0, self._capital.junior_claims * 0.05)

        return PlanOfReorganization(
            secured_recovery_cash=round(secured_cash, 1),
            secured_recovery_new_debt=0.0,
            unsecured_recovery_cash=round(cash_portion, 1),
            unsecured_recovery_equity_pct=round(equity_share, 4),
            junior_recovery_cash=round(junior_cash, 1),
            equity_recovery_pct=round(equity_retention, 4),
        )

    def _improve_debtor_offer(self, improvement_pct: float) -> None:
        """Improve the debtor's current plan by the given percentage of recovery."""
        assert self._domain_state is not None
        assert self._capital is not None
        assert self._financials is not None
        assert self._rng is not None
        plan = self._domain_state.debtor_position
        reorg_val = self._financials.reorganization_value
        unsecured_face = self._capital.unsecured_face_value

        additional_value = improvement_pct * unsecured_face

        # Split improvement between cash and equity
        cash_share = self._rng.uniform(0.3, 0.7)
        plan.unsecured_recovery_cash += additional_value * cash_share
        equity_increase = (additional_value * (1 - cash_share)) / max(reorg_val, 1.0)
        plan.unsecured_recovery_equity_pct = min(
            plan.unsecured_recovery_equity_pct + equity_increase, 0.85
        )

        # Reduce equity retention under pressure
        plan.equity_recovery_pct = max(plan.equity_recovery_pct - 0.03, 0.0)

        # Cap total unsecured recovery at walk-away threshold + some slack
        current = self._compute_current_unsecured_recovery()
        max_recovery = self._debtor_walk_away_unsecured_recovery * 1.20
        if current > max_recovery:
            # Scale back
            overshoot = current - max_recovery
            plan.unsecured_recovery_cash = max(
                plan.unsecured_recovery_cash - overshoot * unsecured_face * 0.5, 0.0
            )

    def _compute_current_unsecured_recovery(self) -> float:
        """Compute unsecured recovery rate under the current debtor plan."""
        assert self._domain_state is not None
        assert self._capital is not None
        assert self._financials is not None
        plan = self._domain_state.debtor_position
        reorg_val = self._financials.reorganization_value
        unsecured_face = self._capital.unsecured_face_value
        if unsecured_face <= 0:
            return 1.0
        total_value = plan.unsecured_recovery_cash + (
            plan.unsecured_recovery_equity_pct * reorg_val
        )
        return min(total_value / unsecured_face, 1.0)

    def _compute_junior_recovery(self) -> float:
        """Compute junior recovery rate under the current debtor plan."""
        assert self._domain_state is not None
        assert self._capital is not None
        plan = self._domain_state.debtor_position
        junior_face = self._capital.junior_claims
        if junior_face <= 0:
            return 1.0
        return min(plan.junior_recovery_cash / junior_face, 1.0)

    def _advance_round(self) -> None:
        """Advance to the next negotiation round."""
        assert self._domain_state is not None
        assert self._capital is not None
        assert self._financials is not None
        if self._domain_state.round_number >= MAX_ROUNDS:
            recovery = min(
                self._financials.liquidation_value
                / self._capital.unsecured_face_value,
                0.5,
            )
            self._terminate("LIQUIDATED", recovery)
            return

        self._domain_state.round_number += 1
        self._domain_state.days_in_bankruptcy += DAYS_PER_ROUND
        self._state.current_round = self._domain_state.round_number

        # Exclusivity expires after round 6
        if self._domain_state.round_number > 6:
            self._domain_state.exclusivity_remaining = False

        # Court hearing scheduled in last 2 rounds
        if self._domain_state.round_number >= 9:
            self._domain_state.court_hearing_scheduled = True

    def _terminate(self, outcome: str, recovery: float) -> None:
        """Mark the episode as terminal."""
        self._done = True
        self._state.outcome = outcome
        self._state.final_recovery_rate = round(recovery, 4)

    def _compute_terminal_reward(self, recovery: float) -> float:
        """Compute the terminal reward.

        reward = (recovery - baseline) * 100
               - 5 * rounds_elapsed
               + 10 if recovery > 0.50
               + 20 if recovery > 0.65
        """
        assert self._domain_state is not None
        rounds_elapsed = min(self._domain_state.round_number, MAX_ROUNDS)
        reward = (recovery - self._baseline_recovery) * 100.0
        reward -= 5.0 * rounds_elapsed
        if recovery > 0.50:
            reward += 10.0
        if recovery > 0.65:
            reward += 20.0
        return round(reward, 2)

    def _build_observation(
        self,
        plan_confirmed: bool = False,
        liquidation_ordered: bool = False,
        negotiation_failed: bool = False,
        reward: Optional[float] = None,
        done: bool = False,
    ) -> NegotiationObservation:
        """Construct a NegotiationObservation from the current internal state."""
        assert self._domain_state is not None
        assert self._capital is not None
        assert self._financials is not None
        ds = self._domain_state
        plan = ds.debtor_position

        return NegotiationObservation(
            done=done,
            reward=reward,
            round_number=ds.round_number,
            days_in_bankruptcy=ds.days_in_bankruptcy,
            exclusivity_remaining=ds.exclusivity_remaining,
            secured_face_value=self._capital.secured_face_value,
            unsecured_face_value=self._capital.unsecured_face_value,
            junior_claims=self._capital.junior_claims,
            revenue=self._financials.revenue,
            ebitda=self._financials.ebitda,
            reorganization_value=self._financials.reorganization_value,
            liquidation_value=self._financials.liquidation_value,
            debtor_plan_unsecured_cash=plan.unsecured_recovery_cash,
            debtor_plan_unsecured_equity_pct=plan.unsecured_recovery_equity_pct,
            debtor_plan_junior_cash=plan.junior_recovery_cash,
            debtor_plan_equity_retention=plan.equity_recovery_pct,
            implied_unsecured_recovery=round(
                self._compute_current_unsecured_recovery(), 4
            ),
            implied_junior_recovery=round(self._compute_junior_recovery(), 4),
            secured_lender_stance=ds.secured_lender_position,
            court_hearing_scheduled=ds.court_hearing_scheduled,
            plan_confirmed=plan_confirmed,
            liquidation_ordered=liquidation_ordered,
            negotiation_failed=negotiation_failed,
        )

    def _build_liquidation_observation(self) -> NegotiationObservation:
        """Build terminal observation for liquidation outcome."""
        assert self._capital is not None
        assert self._financials is not None
        recovery = self._state.final_recovery_rate
        if recovery is None:
            recovery = min(
                self._financials.liquidation_value
                / self._capital.unsecured_face_value,
                0.5,
            )
        reward = self._compute_terminal_reward(recovery)
        return self._build_observation(
            liquidation_ordered=True, reward=reward, done=True
        )
