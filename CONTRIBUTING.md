# Contributing to Distressed Credit Environment

## Adding New Scenario Generators

The environment uses `domain.generate_scenario()` to create random distressed company
profiles. You can extend this with industry-specific generators that produce more
realistic capital structures and financial profiles for particular sectors.

### Architecture

All scenario generators live in `distressed_credit_env/domain.py` and return
`tuple[CapitalStructure, CompanyFinancials]`. The existing `generate_scenario()` function
produces a generic distressed company. Industry-specific generators follow the same
signature but calibrate the random ranges to match sector norms.

### How to Add an Industry Generator

1. **Add the function** to `domain.py` following the existing pattern:

```python
def generate_telecom_scenario(
    seed: Optional[int] = None,
) -> tuple[CapitalStructure, CompanyFinancials]:
    """Generate a distressed telecom company scenario.

    Telecom characteristics:
    - High revenue ($1B-$10B), lower EBITDA margins (15-25%)
    - Heavy capex (15-25% of revenue) for network buildout
    - High secured debt (spectrum licenses as collateral)
    - EV/EBITDA multiples: 5x-7x
    """
    rng = random.Random(seed)

    revenue = rng.uniform(1000.0, 10000.0)
    ebitda_margin = rng.uniform(0.15, 0.25)
    ebitda = revenue * ebitda_margin
    capex_pct = rng.uniform(0.15, 0.25)  # Telecom is capex-heavy
    capex = revenue * capex_pct
    industry_ev_multiple = rng.uniform(5.0, 7.0)
    # ... (follow generate_scenario pattern)

    return capital, financials
```

2. **Key parameters to calibrate per industry:**

| Parameter | Generic | Telecom | Retail | Energy |
|-----------|---------|---------|--------|--------|
| Revenue range ($M) | 200-2,000 | 1,000-10,000 | 500-5,000 | 200-3,000 |
| EBITDA margin | 8-25% | 15-25% | 3-10% | 20-40% |
| Capex (% of rev) | 3-8% | 15-25% | 2-5% | 10-20% |
| EV/EBITDA multiple | 5-9x | 5-7x | 4-7x | 4-8x |
| Secured debt (% of total) | 30-55% | 40-60% | 25-45% | 35-55% |
| Leverage (Debt/EBITDA) | 6-12x | 6-10x | 8-15x | 5-10x |
| Liquidation value (% of EV) | 30-60% | 20-40% | 40-70% | 25-50% |

3. **Register the generator** in `domain.py` by adding it to a registry dict:

```python
SCENARIO_GENERATORS = {
    "generic": generate_scenario,
    "telecom": generate_telecom_scenario,
    "retail": generate_retail_scenario,
    "energy": generate_energy_scenario,
}
```

4. **Add tests** in `tests/test_domain.py` verifying:
   - The generated scenario has valid financial ratios
   - The company is actually distressed (leverage > 5x)
   - The unsecured tranche is the fulcrum security for most seeds
   - Industry-specific constraints hold (e.g., telecom capex > 10% of revenue)

### Industry Notes

**Retail restructuring** (e.g., J.Crew, Neiman Marcus):
- Low margins, high working capital, significant lease obligations
- Liquidation value is relatively high (inventory and real estate)
- Seasonal cash flow patterns affect timing of filing

**Energy restructuring** (e.g., Chesapeake Energy, Whiting Petroleum):
- Reserve-based lending creates complex secured debt structures
- Commodity price sensitivity — EV multiples fluctuate with oil/gas prices
- Hedging contracts are a key hidden variable
- Midstream contracts create large executory contract liabilities

**Telecom restructuring** (e.g., Windstream, Frontier):
- Spectrum licenses are high-value collateral
- Heavy capex requirements constrain free cash flow
- Regulatory approvals required for plan confirmation
- Pension obligations may be significant junior claims

### Code Style

- Use Python `dataclasses` for domain objects (not Pydantic)
- All monetary values in millions of dollars ($M)
- All rates as decimals (0.0 to 1.0), not percentages
- Use a local `random.Random(seed)` instance, never the global `random` module
- Round financial values to 1 decimal place, rates to 4 decimal places

### Testing

Run tests with:
```bash
python -m pytest tests/ -v
```
