# Multi-Agent Extension: Three-Party Restructuring Negotiation

## Overview

This document describes how `distressed_credit_env` would be extended from a single-agent
environment (where the RL agent plays the Ad Hoc Committee of Senior Unsecured Noteholders
against a rule-based debtor) to a **true multi-agent environment** with three independent
agents, each representing a distinct creditor constituency.

## Agent Roles

### Agent 1: Ad Hoc Committee of Senior Unsecured Noteholders (existing)
- **Objective**: Maximize unsecured recovery rate (cash + equity value / face value)
- **Information set**: Public financials, debtor plan, secured lender stance, court status
- **Strategic position**: Fulcrum security — most likely to convert to equity

### Agent 2: Secured Lender Group
- **Objective**: Maximize secured recovery rate while minimizing risk. Prefers cash and
  new first-lien debt over equity (lower risk tolerance).
- **Information set**: Same public information as unsecured, plus access to collateral
  appraisals and borrowing base reports (private information about asset values)
- **Strategic position**: Highest priority, usually recovers near par. Main lever is
  whether to support or oppose the plan — opposition can delay confirmation or force
  better terms for secured lenders (DIP financing, adequate protection payments).

### Agent 3: Official Equity Committee
- **Objective**: Maximize equity retention (percentage of new equity retained by old
  shareholders). In most distressed cases equity is wiped out, so the equity committee
  fights for any recovery at all.
- **Information set**: Same public information, plus access to management (the equity
  committee often aligns with existing management who are also equity holders)
- **Strategic position**: Lowest priority. Wins only when reorganization value exceeds
  all debt claims, or when it can argue the debtor is "solvent" (not truly distressed).

## Extended Action Space

### Secured Lender Group Actions
| Action | Description |
|--------|-------------|
| `SUPPORT_PLAN` | Signal support for the current debtor plan |
| `OPPOSE_PLAN` | Signal opposition; may delay confirmation |
| `DEMAND_ADEQUATE_PROTECTION` | Request interim cash payments during bankruptcy |
| `OFFER_DIP_FINANCING` | Offer debtor-in-possession financing (increases leverage) |
| `CREDIT_BID` | Bid secured claim value for debtor's assets (363 sale threat) |

### Equity Committee Actions
| Action | Description |
|--------|-------------|
| `ACCEPT_WIPEOUT` | Accept zero recovery |
| `DEMAND_EQUITY_RETENTION` | Demand a percentage of new equity |
| `CHALLENGE_VALUATION` | Argue the debtor is undervaluing the company |
| `SEEK_GIFTING` | Request senior classes "gift" a small recovery to equity |
| `THREATEN_LITIGATION` | Threaten to sue directors for breach of fiduciary duty |

## Extended Observation Space

Each agent receives a **different observation** reflecting their asymmetric information:

### Shared (all agents see)
- Round number, days in bankruptcy, exclusivity status
- Public financials (revenue, EBITDA, disclosed reorganization value)
- Current debtor plan terms for all classes
- Court hearing schedule

### Secured-only
- `collateral_appraised_value`: Appraised value of secured collateral ($M)
- `borrowing_base_utilization`: % of borrowing base drawn (indicates asset quality)
- `dip_financing_outstanding`: Whether DIP financing is in place

### Equity-only
- `management_projections_upside`: Management's internal 3-year revenue projection
- `director_liability_exposure`: Estimated D&O insurance coverage ($M)

### Hidden from all (debtor private)
- True reorganization value (5-15% above disclosed)
- Debtor's walk-away thresholds per class
- Debtor's preferred plan structure

## Extended Reward Structure

### Secured Lender Group
```
reward = (secured_recovery - 0.90) * 200    # Baseline: expect 90% recovery
       + 20 if all_cash_recovery              # Prefer low-risk cash
       - 10 * rounds_elapsed                  # Hate delays (interest not accruing)
       + 15 if dip_financing_approved          # DIP fees are profitable
```

### Equity Committee
```
reward = equity_retention_pct * 500           # Any recovery is a huge win
       + 30 if equity_retention > 0.05         # Retaining >5% is a major victory
       - 3 * rounds_elapsed                    # Less time-sensitive than lenders
       - 50 if liquidation_ordered             # Liquidation always wipes out equity
```

### Unsecured Committee (existing, adjusted)
```
reward = (unsecured_recovery - baseline) * 100
       - 5 * rounds_elapsed
       + 10 if recovery > 0.50
       + 20 if recovery > 0.65
       + 5 if equity_wipeout                   # APR enforcement benefits unsecured
```

## Inter-Agent Dynamics

The key strategic tensions in the multi-agent setting:

1. **Unsecured vs. Equity**: Zero-sum over the residual value above secured claims.
   The unsecured committee benefits from wiping out equity (strict APR enforcement),
   while equity fights for any retention.

2. **Secured vs. Unsecured**: Normally aligned (both want plan confirmation), but
   conflict over adequate protection payments (which reduce cash available for
   unsecured) and DIP financing terms.

3. **Secured vs. Debtor**: The secured group can use credit bidding to threaten a
   363 sale, which bypasses the plan process entirely. This gives secured lenders
   enormous leverage.

4. **Coalition dynamics**: Unsecured and equity may temporarily align against secured
   lenders if the secured group is extracting too much value. Two of three impaired
   classes must accept the plan, creating coalition incentives.

## Implementation Architecture

### Environment Changes
- `DistressedCreditEnv` becomes `MultiAgentDistressedCreditEnv`
- `step()` accepts actions from all three agents simultaneously (or sequentially within a round)
- Internal debtor AI must respond to three competing sets of demands
- Victory conditions: plan confirmed requires acceptance by at least one impaired class
  (with cramdown available for rejecting classes)

### OpenEnv Integration: RFC 005 (Agentic Harness Integration)

This multi-agent extension maps onto OpenEnv RFC 005's agentic harness framework:

- **Agent Registry**: Each agent type (secured, unsecured, equity) is registered as a
  separate agent class with its own action/observation types
- **Turn Management**: The environment manages turn order within each round — all three
  agents submit actions, then the debtor responds
- **Observation Routing**: The harness routes different observations to different agents
  based on their information set
- **Reward Attribution**: Each agent receives its own reward signal based on its
  class-specific objective function
- **Episode Lifecycle**: The harness manages shared episode state while allowing agents
  to maintain private state (e.g., internal valuation models)

The agentic harness pattern is well-suited here because the agents have:
- **Heterogeneous action spaces** (different legal rights and tools)
- **Asymmetric information** (different private observations)
- **Coupled outcomes** (the plan affects all classes simultaneously)
- **Strategic interdependence** (each agent's optimal action depends on others' actions)

### Migration Path
1. Factor out the debtor AI into a standalone `DebtorAgent` class
2. Create `SecuredLenderAgent` and `EquityCommitteeAgent` with their action/observation types
3. Implement `MultiAgentDistressedCreditEnv` with round-based turn management
4. Register all agents with the OpenEnv agentic harness
5. Add coalition detection and cramdown logic to the environment
