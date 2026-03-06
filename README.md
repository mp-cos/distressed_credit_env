# Distressed Credit Environment

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![OpenEnv Compatible](https://img.shields.io/badge/OpenEnv-compatible-orange)

**The first reinforcement learning environment for corporate Chapter 11 restructuring negotiation.** The agent plays the Ad Hoc Committee of Senior Unsecured Noteholders — the fulcrum security in a distressed capital structure — and must negotiate a Plan of Reorganization against a rule-based debtor AI to maximize creditor recovery value. Built on [OpenEnv](https://github.com/meta-pytorch/OpenEnv) with Gymnasium-style semantics.

---

## The Domain

When a company can no longer service its debt, it may file for protection under Chapter 11 of the U.S. Bankruptcy Code. Unlike Chapter 7 (liquidation), Chapter 11 allows the company to continue operating while it negotiates a **Plan of Reorganization** (POR) with its creditors. The debtor proposes a plan specifying what each creditor class receives — cash, new debt instruments, or equity in the reorganized company. Each class votes on the plan: a class accepts if more than two-thirds by dollar value *and* more than one-half by number of claims vote in favor. The bankruptcy court can confirm a plan over a rejecting class through **cramdown**, but only if the plan satisfies the "fair and equitable" standard.

Creditors are organized into classes by seniority, governed by the **Absolute Priority Rule** (APR). The priority waterfall runs: (1) Secured Lenders (first lien debt collateralized by company assets, typical recovery 70-100%), (2) Senior Unsecured Noteholders (high-yield bonds without collateral, typical recovery 20-60%), (3) Junior Unsecured and Trade Claims (supplier invoices, subordinated debt, typical recovery 0-30%), and (4) Equity Holders (common shareholders, typically wiped out in distressed cases). The **fulcrum security** — the most senior class not expected to be repaid in full — is where the real negotiation happens, because that class converts its debt claims into equity ownership of the reorganized company.

This creates a sequential decision problem with adversarial dynamics, hidden information, and high-dimensional strategy. The debtor's management team wants to minimize distributions to creditors to preserve equity value. The secured lenders want certainty and speed. The unsecured committee — the agent in this environment — must navigate competing stakeholder interests, decide when to push for better terms vs. when to accept, and manage the risk that prolonged negotiation leads to value-destroying liquidation. Each negotiation round consumes time and money (professional fees of $1-5M/month are typical in large Chapter 11 cases), creating urgency that shifts the strategic landscape.

## Environment Design

| Component | Description |
|-----------|-------------|
| **Observation Space** | 18-dimensional mixed (continuous financials + discrete status flags) |
| **Action Space** | Discrete (6 action types) + continuous counter-proposal parameters |
| **Reward** | Sparse terminal reward: recovery above liquidation baseline x 100 |
| **Episode Length** | Max 10 rounds (~10 steps) |
| **Stochasticity** | Scenario randomization, debtor AI noise, information revelation |

### Observation Fields

| Field | Type | Description |
|-------|------|-------------|
| `round_number` | int | Current negotiation round (1-10) |
| `days_in_bankruptcy` | int | Simulated days elapsed since petition |
| `exclusivity_remaining` | bool | Whether debtor retains exclusive right to file a plan |
| `secured_face_value` | float | Face value of secured debt ($M) |
| `unsecured_face_value` | float | Face value of senior unsecured notes ($M) |
| `junior_claims` | float | Junior unsecured and trade claims ($M) |
| `revenue` | float | LTM revenue ($M) |
| `ebitda` | float | LTM EBITDA ($M) |
| `reorganization_value` | float | Estimated enterprise value of reorganized company ($M) |
| `liquidation_value` | float | Estimated value in Chapter 7 liquidation ($M) |
| `debtor_plan_unsecured_cash` | float | Cash offered to unsecured holders ($M) |
| `debtor_plan_unsecured_equity_pct` | float | Equity stake offered to unsecured holders (0-1) |
| `debtor_plan_junior_cash` | float | Cash offered to junior claimants ($M) |
| `debtor_plan_equity_retention` | float | Equity retained by old shareholders (0-1) |
| `implied_unsecured_recovery` | float | Implied unsecured recovery rate (0-1) |
| `implied_junior_recovery` | float | Implied junior recovery rate (0-1) |
| `secured_lender_stance` | str | SUPPORT / NEUTRAL / OPPOSE |
| `court_hearing_scheduled` | bool | Whether a confirmation hearing is imminent |

### Action Space

| Action | Description |
|--------|-------------|
| `ACCEPT_PLAN` | Accept the debtor's current plan — terminates episode |
| `REJECT_PLAN` | Reject without counter-proposal — debtor improves offer slightly |
| `COUNTER_PROPOSAL` | Submit specific terms (cash, equity %, junior allocation, equity wipeout) |
| `FILE_OBJECTION` | File formal objection — 8-12% recovery improvement, max 2 per episode |
| `REQUEST_INFORMATION` | Request disclosure (noisy liquidation analysis) — costs one round |
| `SEEK_ALTERNATIVE_PLAN` | File competing plan (30% success if exclusivity expired, round > 6) |

### Reward Function

```
reward = (final_unsecured_recovery - liquidation_baseline) * 100
       - 5 * rounds_elapsed
       + 10 if recovery > 0.50
       + 20 if recovery > 0.65
```

The agent is rewarded for extracting value *above* what creditors would receive in liquidation. The round penalty encourages efficiency; the threshold bonuses reward exceptional outcomes.

## Quick Start

### Direct Usage (no server required)

```python
from distressed_credit_env.server.environment import DistressedCreditEnv
from distressed_credit_env.models import NegotiationAction

env = DistressedCreditEnv()
obs = env.reset(seed=42)

print(f"Round {obs.round_number}: Recovery = {obs.implied_unsecured_recovery:.1%}")

# Negotiate: reject, then counter-propose, then accept
obs = env.step(NegotiationAction(action_type="REJECT_PLAN"))
obs = env.step(NegotiationAction(
    action_type="COUNTER_PROPOSAL",
    counter_proposal={
        "unsecured_cash_ask": 0.0,
        "unsecured_equity_ask": 0.35,
        "junior_cash_ask": 0.0,
        "equity_wipeout": 1.0,
    },
))
obs = env.step(NegotiationAction(action_type="ACCEPT_PLAN"))

print(f"Outcome: {env.state.outcome}, Recovery: {env.state.final_recovery_rate:.1%}")
print(f"Reward: {obs.reward:.2f}")
```

### Client-Server Usage (via OpenEnv)

```bash
# Start the server
uvicorn distressed_credit_env.server.app:app --port 8000
```

```python
from distressed_credit_env import DistressedCreditEnvClient, NegotiationAction

with DistressedCreditEnvClient(base_url="ws://localhost:8000") as client:
    result = client.reset(seed=42)
    while not result.done:
        summary = client.get_recovery_summary(result.observation)
        print(f"Round {summary['round']}: {summary['implied_recovery']['unsecured']}")

        proposal = client.suggest_counter_proposal(result.observation)
        action = NegotiationAction(action_type="COUNTER_PROPOSAL", counter_proposal=proposal)
        result = client.step(action)
```

## Themes

This environment connects to five:

**Long-Horizon Planning** — The 10-round negotiation has path-dependent outcomes. Early objections build leverage but consume rounds; early acceptance leaves value on the table. The agent must plan across the full horizon.

**Multi-Agent Strategic Reasoning** — The debtor AI has hidden private information (true reorganization value, walk-away thresholds) and strategic objectives that conflict with the agent's. The secured lender stance evolves based on agent actions.

**Grounded Interaction** — Every action maps to a real legal move (Section 1129(b) objections, Section 1125 disclosure requests, Section 1121 exclusivity). Observations use real financial metrics. Learned policies are interpretable by domain experts.

**Recursive Self-Improvement** — The `REQUEST_INFORMATION` action reveals noisy estimates of hidden variables. The agent must decide when to spend rounds gathering information vs. acting on current beliefs — the classic explore-exploit tradeoff.

**Tool Use and Integration** — The environment's counter-proposal action requires the agent to reason about financial valuation (EV/EBITDA multiples, recovery waterfalls) and output structured numerical parameters, not just discrete choices.

## Scenario Library

The default `generate_scenario(seed)` function produces randomized distressed companies with:

| Parameter | Range | Rationale |
|-----------|-------|-----------|
| Revenue | $200M - $2B | Mid-market to large-cap |
| EBITDA margin | 8% - 25% | Distressed but operating |
| Leverage (Debt/EBITDA) | 6x - 12x | Unsustainable debt load |
| EV/EBITDA multiple | 5x - 9x | Sector-dependent valuation |
| Secured debt share | 30% - 55% | Typical first-lien proportion |
| Liquidation value | 30% - 60% of EV | Asset-dependent recovery |

Industry-specific generators (telecom, retail, energy) can be added following the pattern in `CONTRIBUTING.md`.

## Extending the Environment

See [CONTRIBUTING.md](CONTRIBUTING.md) for instructions on:
- Adding industry-specific scenario generators
- Parameter calibration tables by sector
- Code style and testing conventions

See [examples/multi_agent_extension.md](examples/multi_agent_extension.md) for the multi-agent design document.

## Project Structure

```
distressed_credit_env/
├── __init__.py          # Package exports
├── models.py            # Pydantic models (Action, Observation, State)
├── domain.py            # Domain logic (capital structure, POR, recovery waterfall)
├── client.py            # EnvClient subclass with convenience methods
├── openenv.yaml         # OpenEnv manifest
├── pyproject.toml       # Package configuration
├── README.md            # This file
└── server/
    ├── __init__.py
    ├── environment.py   # Environment with debtor AI and reward function
    ├── app.py           # FastAPI application with web interface
    ├── requirements.txt
    └── Dockerfile
```

## License

MIT
