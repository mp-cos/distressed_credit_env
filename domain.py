"""Pure Python domain logic for Chapter 11 restructuring simulation.

This module contains the core data structures and business logic for modeling
a corporate Chapter 11 restructuring negotiation. All classes use Python
dataclasses (not Pydantic) as these are internal domain objects.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CapitalStructure:
    """Represents the pre-petition capital structure of a distressed company.

    All monetary values are in millions of dollars ($M).
    """

    secured_face_value: float
    secured_interest_rate: float
    unsecured_face_value: float
    unsecured_interest_rate: float
    junior_claims: float
    equity_book_value: float

    # These will be set via __post_init__ referencing CompanyFinancials,
    # but total_debt is self-contained.

    @property
    def total_debt(self) -> float:
        """Sum of all debt tranches."""
        return self.secured_face_value + self.unsecured_face_value + self.junior_claims

    def leverage_ratio(self, ebitda: float) -> float:
        """Total debt divided by EBITDA. Values above 6x generally indicate distress."""
        if ebitda <= 0:
            return float("inf")
        return self.total_debt / ebitda


@dataclass
class CompanyFinancials:
    """Last-twelve-months (LTM) financial profile of the debtor.

    All monetary values are in millions of dollars ($M).
    """

    revenue: float
    ebitda: float
    capex: float
    industry_ev_multiple: float
    liquidation_value: float

    @property
    def ebitda_margin(self) -> float:
        """EBITDA as a percentage of revenue."""
        if self.revenue <= 0:
            return 0.0
        return self.ebitda / self.revenue

    @property
    def free_cash_flow(self) -> float:
        """Simplified unlevered free cash flow: EBITDA minus capex."""
        return self.ebitda - self.capex

    @property
    def reorganization_value(self) -> float:
        """Enterprise value of the reorganized company, derived from comparable multiples."""
        return self.ebitda * self.industry_ev_multiple


@dataclass
class PlanOfReorganization:
    """A proposed Plan of Reorganization (POR) specifying distributions to each class.

    In Chapter 11, the debtor (or a competing plan proponent) files a POR that
    specifies what each creditor class receives. Distributions can be cash,
    new debt instruments, or equity in the reorganized entity.

    All monetary values are in millions of dollars ($M).
    Equity percentages are expressed as decimals (0.0 to 1.0).
    """

    secured_recovery_cash: float = 0.0
    secured_recovery_new_debt: float = 0.0
    unsecured_recovery_cash: float = 0.0
    unsecured_recovery_equity_pct: float = 0.0
    junior_recovery_cash: float = 0.0
    equity_recovery_pct: float = 0.0

    @property
    def total_cash_distributed(self) -> float:
        """Total cash outflows under this plan."""
        return (
            self.secured_recovery_cash
            + self.unsecured_recovery_cash
            + self.junior_recovery_cash
        )

    def implied_unsecured_recovery_rate(
        self,
        financials: CompanyFinancials,
        unsecured_face_value: float,
    ) -> float:
        """Compute the implied recovery rate for senior unsecured noteholders.

        Recovery = (cash received + value of equity received) / face value of claims.
        The equity value is computed as pct_of_new_equity * reorganization_value,
        but note that equity value must be net of all senior claims paid via
        new debt or retained in the capital structure.

        For simplicity, we value the equity stake as:
            unsecured_equity_pct * reorganization_value

        This is a rough approximation — in practice, the equity would be valued
        net of any new debt on the reorganized balance sheet.
        """
        equity_value = self.unsecured_recovery_equity_pct * financials.reorganization_value
        total_recovery_value = self.unsecured_recovery_cash + equity_value
        if unsecured_face_value <= 0:
            return 1.0
        return min(max(total_recovery_value / unsecured_face_value, 0.0), 1.0)


def compute_recovery_rates(
    por: PlanOfReorganization,
    financials: CompanyFinancials,
    capital: CapitalStructure,
) -> dict[str, float]:
    """Compute recovery rates for each creditor class under a proposed POR.

    Applies the Absolute Priority Rule (APR): senior classes must be paid in
    full before junior classes receive any distribution. If the reorganization
    value is insufficient to pay a class in full, that class receives a pro-rata
    share of the residual value and all junior classes receive zero.

    Returns:
        Dictionary with keys "secured", "unsecured", "junior", "equity" and
        float values in [0.0, 1.0] representing each class's recovery rate.
    """
    reorg_value = max(financials.reorganization_value, 0.0)
    remaining_value = reorg_value

    requested_secured = max(
        por.secured_recovery_cash + por.secured_recovery_new_debt,
        0.0,
    )
    requested_unsecured = max(
        por.unsecured_recovery_cash
        + por.unsecured_recovery_equity_pct * reorg_value,
        0.0,
    )
    requested_junior = max(por.junior_recovery_cash, 0.0)
    requested_equity = max(por.equity_recovery_pct * reorg_value, 0.0)

    # --- Secured creditors (first priority) ---
    secured_claim = max(capital.secured_face_value, 0.0)
    if secured_claim > 0:
        secured_payout = min(requested_secured, secured_claim, remaining_value)
        secured_recovery = secured_payout / secured_claim
    else:
        secured_payout = 0.0
        secured_recovery = 1.0
    remaining_value -= secured_payout

    # --- Senior unsecured noteholders (second priority) ---
    unsecured_claim = max(capital.unsecured_face_value, 0.0)
    unsecured_allowed = secured_recovery >= 1.0
    if unsecured_claim > 0 and unsecured_allowed and remaining_value > 0:
        unsecured_payout = min(requested_unsecured, unsecured_claim, remaining_value)
        unsecured_recovery = unsecured_payout / unsecured_claim
    elif unsecured_claim > 0:
        unsecured_payout = 0.0
        unsecured_recovery = 0.0
    else:
        unsecured_payout = 0.0
        unsecured_recovery = 1.0
    remaining_value -= unsecured_payout

    # --- Junior / trade claims (third priority) ---
    junior_claim = max(capital.junior_claims, 0.0)
    junior_allowed = secured_recovery >= 1.0 and unsecured_recovery >= 1.0
    if junior_claim > 0 and junior_allowed and remaining_value > 0:
        junior_payout = min(requested_junior, junior_claim, remaining_value)
        junior_recovery = junior_payout / junior_claim
    elif junior_claim > 0:
        junior_payout = 0.0
        junior_recovery = 0.0
    else:
        junior_payout = 0.0
        junior_recovery = 1.0
    remaining_value -= junior_payout

    # --- Equity holders (residual claimants) ---
    equity_claim = max(capital.equity_book_value, 0.0)
    equity_allowed = (
        secured_recovery >= 1.0
        and unsecured_recovery >= 1.0
        and junior_recovery >= 1.0
    )
    if equity_claim > 0 and equity_allowed and remaining_value > 0:
        equity_payout = min(requested_equity, remaining_value)
        equity_recovery = min(equity_payout / equity_claim, 1.0)
    else:
        equity_recovery = 0.0

    return {
        "secured": round(min(secured_recovery, 1.0), 4),
        "unsecured": round(min(unsecured_recovery, 1.0), 4),
        "junior": round(min(junior_recovery, 1.0), 4),
        "equity": round(min(equity_recovery, 1.0), 4),
    }


def generate_scenario(
    seed: Optional[int] = None,
) -> tuple[CapitalStructure, CompanyFinancials]:
    """Generate a random but plausible distressed company scenario.

    The scenario is calibrated so that the company is genuinely distressed:
    leverage is 6x–12x EBITDA, and the reorganization value (EV/EBITDA-based)
    is typically insufficient to pay all creditors in full, making the senior
    unsecured tranche the "fulcrum security."

    Args:
        seed: Random seed for reproducibility.

    Returns:
        A (CapitalStructure, CompanyFinancials) tuple.
    """
    rng = random.Random(seed)

    # --- Company financials ---
    revenue = rng.uniform(200.0, 2000.0)
    ebitda_margin = rng.uniform(0.08, 0.25)
    ebitda = revenue * ebitda_margin
    capex_pct = rng.uniform(0.03, 0.08)
    capex = revenue * capex_pct
    industry_ev_multiple = rng.uniform(5.0, 9.0)
    reorg_value = ebitda * industry_ev_multiple
    liquidation_pct = rng.uniform(0.30, 0.60)
    liquidation_value = reorg_value * liquidation_pct

    # --- Capital structure (designed to be distressed) ---
    leverage = rng.uniform(6.0, 12.0)
    total_debt = ebitda * leverage

    # Split debt across tranches with realistic proportions
    secured_pct = rng.uniform(0.30, 0.55)
    unsecured_pct = rng.uniform(0.30, 0.50)
    # Junior gets the remainder
    junior_pct = 1.0 - secured_pct - unsecured_pct
    if junior_pct < 0.05:
        # Ensure junior tranche is at least 5% of total debt
        junior_pct = 0.05
        # Rebalance
        excess = secured_pct + unsecured_pct + junior_pct - 1.0
        secured_pct -= excess / 2
        unsecured_pct -= excess / 2

    secured_face = total_debt * secured_pct
    unsecured_face = total_debt * unsecured_pct
    junior_claims = total_debt * junior_pct

    secured_rate = rng.uniform(0.04, 0.08)   # L + spread, typical first lien
    unsecured_rate = rng.uniform(0.07, 0.12)  # High-yield note coupon

    # Equity book value (often low or negative for distressed companies)
    equity_book = rng.uniform(-200.0, 300.0)

    capital = CapitalStructure(
        secured_face_value=round(secured_face, 1),
        secured_interest_rate=round(secured_rate, 4),
        unsecured_face_value=round(unsecured_face, 1),
        unsecured_interest_rate=round(unsecured_rate, 4),
        junior_claims=round(junior_claims, 1),
        equity_book_value=round(max(equity_book, 0.0), 1),  # Floor at 0
    )

    financials = CompanyFinancials(
        revenue=round(revenue, 1),
        ebitda=round(ebitda, 1),
        capex=round(capex, 1),
        industry_ev_multiple=round(industry_ev_multiple, 2),
        liquidation_value=round(liquidation_value, 1),
    )

    return capital, financials


@dataclass
class NegotiationState:
    """Tracks the current state of the restructuring negotiation.

    This is the domain-level negotiation state (not the OpenEnv State model).
    """

    round_number: int = 1
    debtor_position: PlanOfReorganization = field(default_factory=PlanOfReorganization)
    committee_counter: PlanOfReorganization = field(default_factory=PlanOfReorganization)
    secured_lender_position: str = "NEUTRAL"  # "SUPPORT", "NEUTRAL", "OPPOSE"
    days_in_bankruptcy: int = 0
    exclusivity_remaining: bool = True
    court_hearing_scheduled: bool = False
