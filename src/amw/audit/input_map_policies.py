"""
amw.audit.input_map_policies
============================
**The input map of the policy workbooks: every input of the whole life, annuity, pension and long-term care workbooks.**

Inputs : none: it is a list.
Calc   : none.
Outputs: `WHOLE_LIFE_RESERVE`, `ANNUITY_RESERVE`, `PENSION_RESERVE`, `LTC_PROJECTION` and `LTC_RESERVE`: an `Entry` for each input, in the order of
         the workbook's sheets.

Upstream  : `input_map` (`Entry`, and the functions that make one), `engine_code` (`Place`).
Downstream: the workbooks' `Input map` sheets.
Back-trace: `docs/guide.md`; `docs/data-dictionary.md` has every column of a policy file, and what a blank one is taken as.
"""

from __future__ import annotations

from typing import Tuple

from .engine_code import Place
from .input_map import Entry, assumption, contract, in_code, multiple, policy, setting, shown

_ACTIVE, _CASH_FLOWS, _CLAIMS = "projection/engine/active.py", "projection/engine/cashflows.py", "projection/engine/claims.py"
_LIFE, _VALUES, _RATES = "projection/engine/life.py", "projection/engine/policy_values.py", "projection/engine/rate_sensitive.py"
_GUARANTEES, _RUNNER, _LAW = "projection/engine/guarantee_periods.py", "projection/engine/runner.py", "projection/statutory.py"
_CENSUS, _PAYMENTS, _PENSION = "projection/engine/payout_census.py", "projection/engine/payout_streams.py", "projection/engine/payout_reserves.py"
_POINTS, _MORTALITY, _TABLES, _PROVIDERS = "core/model_point.py", "core/mortality.py", "assumptions/tables.py", "assumptions/providers.py"
_TERMS, _PRODUCTS = "projection/engine/terms.py", "projection/products.py"

# ---------------------------------------------------------------------------
# What several of the workbooks have
# ---------------------------------------------------------------------------

_NAME = policy("model_point_id", "Name of the policy", "9", Place("projection/engine/frame.py", "_assemble_frame", '"model_point_id": np.repeat('))
_ISSUED = policy("issue_date", "Date of issue", "0, 1d", Place(_POINTS, "months_in_force", 'issue = pd.to_datetime('),
                 Place(_POINTS, "issue_months", 'issued = month_of("issue_date")'))
_VALUED = policy("valuation_date", "Valuation date", "0", Place(_POINTS, "months_in_force", "valuation = pd.to_datetime("))
_DURATION = policy("duration_months", "Months in force at the valuation date, for a policy without both dates", "0",
                   Place(_POINTS, "months_in_force", 'months = pd.to_numeric('))
_AGE = policy("issue_age", "Age at issue", "0", Place(_POINTS, "duration_grid", 'issue_age = model_points["issue_age"]'))
_LIVES = policy("count", "How many policies the row stands for", "2", Place(_ACTIVE, "_active_at_start", '_col(model_points, "count"'))
_MODE = policy("premium_mode", "Premiums a year", "5b", Place(_CASH_FLOWS, "_premium_mode", "mode = _col("))
_PAYING = policy("premium_paying_years", "Policy years that premiums are paid for", "5b", Place(_CASH_FLOWS, "_premium_due", "premium_paying = "))
_PREMIUM = policy("annual_premium", "Premium a year ($)", "5", Place(_CASH_FLOWS, "_project_premium_and_expenses", "premium = active * _col("))
_ENDS_AT = policy("maturity_age", "Age at which the policy ends", "2", Place(_ACTIVE, "_maturity_ages", 'return _col(model_points, "maturity_age"'))
_PAID_UP = policy("status", "Status: active, or paid up", "5b", Place(_POINTS, "_paid_up_as_active", 'paid = as_words(model_points["status"])'))
_OF_CLASS = Place(_TABLES, "resolve_coords_grid", "coords[ax] = model_points[ax]")
_GENDER, _SMOKER, _UNDERWRITING = (policy(name, f"{what}, for tables of rates that go by it", "1", _OF_CLASS) for name, what in (
    ("gender", "Gender"), ("smoker_status", "Smoker or not"), ("underwriting_class", "Underwriting class")))
#: Any other column a table of the company's own is by.
_OTHER_CLASS = Entry("Policies.*", "Any other class that a table of rates goes by", "Policy file: the column of that name", (_OF_CLASS,), "1")

_MULTIPLIED = Place(_ACTIVE, "_build_decrement_arrays", "target[a] *= mult")
_MORTALITY_MULTIPLE = multiple("Mortality_multiple", "Multiple of best estimate mortality", "mortality", "1", _MULTIPLIED)
_LAPSE_MULTIPLE = multiple("Lapse_multiple", "Multiple of best estimate lapses", "lapse", "1", _MULTIPLIED)
_IMPROVEMENT = Entry("Improvement", "Faster improvement in mortality than the table's, a year",
                     "`amw.core.Basis`: `mortality_improvement`. A what-if's `mortality_improvement` in company.json adds to it",
                     (Place(_ACTIVE, "_extra_improvement", "return (1.0 - basis.mortality_improvement)"),), "1")
_READ_TABLE = Place(_PROVIDERS, "_TableProvider.annual_rate_grid", "annual = np.broadcast_to(table.lookup(")
_READ_FACTOR = Place(_PROVIDERS, "_TableProvider.annual_rate_grid", "annual = np.minimum(annual * np.broadcast_to(modifier.lookup(")
_AS_DECREMENT = Place(_ACTIVE, "_build_decrement_arrays", "target[a][:] = prov.rate_grid(")
_IN_RESERVE = Place(_LIFE, "_annual_mortality", "q = reserve_basis.provider.annual_rate_grid(")


def _tables(sheet: str, what: str, kind: str, name: str, step: str, *read: Place) -> Tuple[Entry, ...]:
    """An assumption's rates and, where the set has them, the factors they are multiplied by."""
    return (assumption(f"{sheet} table", what, f"tables.{kind}.{name}", step, *read, _READ_TABLE),
            assumption(f"{sheet} factors", f"{what}: the factors the rates are multiplied by", f"tables.{kind}.modifiers.{name}", step, _READ_FACTOR))


def _mortality_tables(sheet: str, what: str, kind: str, step: str, *read: Place) -> Tuple[Entry, ...]:
    """The same for mortality, whose published tables can also have an improvement scale, or be chosen by year of issue."""
    name = f"tables.{kind}.mortality"
    return (*_tables(sheet, what, kind, "mortality", step, *read),
            assumption(f"{sheet} improvement", f"{what}: improvement by calendar year", f"{name}`, each table's `improvement_id", "1b",
                       Place(_MORTALITY, "GenerationalTable.lookup", "factor = self.scale.factor(")),
            assumption(f"{sheet} tables", f"{what}: which table is for which years of issue",
                       f"{name}`, each table's `first_issue_year` and `last_issue_year",
                       "1d", Place(_MORTALITY, "IssueYearTable.lookup", "inside = (year >=")),
            assumption(f"{sheet} *", f"{what}: the table for those years of issue", name, f"{step}, 1d", *read, _READ_TABLE,
                       Place(_MORTALITY, "IssueYearTable.lookup", "out[inside] = table.lookup(")))


_OWN_METHOD = Place(_RUNNER, "ProjectionEngine._resolve_methods", 'for v in model_points["valuation_method"]')
_USUAL_METHOD = Place(_RUNNER, "ProjectionEngine._resolve_methods", "default = ")
_TIMING = "reserve_timing.statutory"
_OWN_RATE = policy("valuation_interest_rate", "Valuation interest rate of the policy's own", "1d", Place(_LIFE, "_valuation_rate", "given = _col("))
_USUAL_RATE = assumption("Usual_rate", "Valuation interest rate where the table by year of issue has none", "interest.statutory", "1d",
                         Place(_LIFE, "_valuation_rate", "curve_rate = "))
_RATE_TABLE = assumption("Valuation interest", "Maximum valuation and nonforfeiture interest rates, by year of issue",
                         "interest_by_issue_year.statutory", "1d",
                         Place(_LIFE, "_valuation_rate", "by_issue_year = _rates_by_issue_year("),
                         Place("assumptions/valuation_interest.py", "rate_by_issue_year", "inside = (year >= first)"))
_VM22_FROM = assumption("VM22_from", "First year of issue under VM-22", "vm22_from_issue_year.statutory", "1d",
                        Place(_LIFE, "_under_vm22", "start = reserve_basis.vm22_from_issue_year"))
_VM22_EXEMPT = assumption("VM22_exempt", "The formula reserve for later issues too (1 = yes)",
                          "annuity_pbr_exempt.statutory` or `vm22_exclusion_test_passed.statutory",
                          "1d", Place(_LIFE, "_under_vm22", "if start is None or reserve_basis.annuity_pbr_exempt"))
_MARKET = setting("Market rates", "Market interest rates of each economic scenario, by month and term", "scenarios", "S0",
                  Place("runner/liability_scenarios.py", "market_rates", "scenario.spot_rates"),
                  Place("core/market.py", "MarketRates.rate", "return self.rates[row, j] *"))
_CHOSEN = (shown("Chosen_policy", "Policy shown month by month"), shown("Chosen_scenario", "Economic scenario shown"),
           shown("Chosen_month", "Month whose reserve is explained"))

# ---------------------------------------------------------------------------
# Whole life
# ---------------------------------------------------------------------------

WHOLE_LIFE_RESERVE: Tuple[Entry, ...] = (
    _NAME, _ISSUED, _VALUED, _DURATION,
    _AGE.also("6d", Place(_LIFE, "_years_to_maturity", '_col(model_points, "issue_age"')),
    _LIVES,
    policy("face_amount", "Face amount ($)", "2b, 6d, 6g", Place(_VALUES, "_exit_benefits", "face = _col("),
           Place(_LIFE, "_curtate_life_held", "face = _col("),
           Place(_VALUES, "_anniversary_value_grid", 'return _col(model_points, "face_amount"')),
    _PREMIUM.also("6h", Place(_LIFE, "_curtate_life_held", "annual = _col(")),
    _MODE.also("6d", Place(_LIFE, "_curtate_life_held", "mode = _premium_mode(")),
    _PAYING.also("6d, 6g", Place(_LIFE, "_valuation_reserves", '_col(model_points, "premium_paying_years"'),
                 Place(_LIFE, "_minimum_cash_values", '_col(model_points, "premium_paying_years"')),
    _PAID_UP, _ENDS_AT,
    policy("valuation_method", "Reserve method of the policy's own", "6d", _OWN_METHOD),
    _OWN_RATE,
    policy("nonforfeiture_rate", "Nonforfeiture interest rate of the policy's own", "6g", Place(_LIFE, "_nonforfeiture_interest", "given = _col(")),
    _GENDER, _SMOKER, _OTHER_CLASS,
    _MORTALITY_MULTIPLE, _IMPROVEMENT, _LAPSE_MULTIPLE,
    assumption("Usual_method", "Reserve method for a policy that does not name its own", "valuation_method.statutory", "6d", _USUAL_METHOD),
    assumption("Reserve_timing", "Reserve held between anniversaries: mean, mid-terminal or interpolated", _TIMING, "6d",
               Place(_LIFE, "_curtate_life_held", "timing = reserve_basis.reserve_timing")),
    assumption("Immediate_claims", "Death claims valued as paid at once (1 = yes)", "immediate_payment_of_claims.statutory", "6d",
               Place(_LIFE, "_valuation_reserves", "claims = immediate_claims_factor(rate) if")),
    _USUAL_RATE,
    assumption("VM20_from", "First year of issue under VM-20", "vm20_from_issue_year.statutory", "1d",
               Place(_LIFE, "_vm20_methods", "start = reserve_basis.vm20_from_issue_year")),
    assumption("PBR_exempt", "Exempt from VM-20 (1 = yes)", "life_pbr_exempt.statutory", "1d",
               Place(_LIFE, "_vm20_methods", "reserve_basis.life_pbr_exempt")),
    in_code("Cap_premium_years", "Premium years of the plan that caps CRVM's expense allowance", "CRVM_CAP_PREMIUM_YEARS",
            Place(_LAW, "", "CRVM_CAP_PREMIUM_YEARS ="), "6d", Place(_LAW, "curtate_life_reserves", "np.full(P, CRVM_CAP_PREMIUM_YEARS)")),
    in_code("Rate_multiple", "Nonforfeiture interest rate, as a multiple of the valuation rate", "NONFORFEITURE_RATE_MULTIPLE",
            Place(_LAW, "", "NONFORFEITURE_RATE_MULTIPLE ="), "6g", Place(_LAW, "nonforfeiture_interest_rate",
                                                                          "steps = NONFORFEITURE_RATE_MULTIPLE")),
    in_code("Rate_floor", "Lowest nonforfeiture interest rate before the Valuation Manual", "PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR",
            Place(_LAW, "", "PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR ="), "6g",
            Place(_LAW, "nonforfeiture_interest_rate", "return max(rate, PRE_VALUATION_MANUAL_NONFORFEITURE_FLOOR)")),
    in_code("Manual_from", "First year of issue under the Valuation Manual", "VALUATION_MANUAL_OPERATIVE_YEAR",
            Place(_LAW, "", "VALUATION_MANUAL_OPERATIVE_YEAR ="), "6g",
            Place(_LAW, "nonforfeiture_interest_rate", "if int(issue_year) < VALUATION_MANUAL_OPERATIVE_YEAR")),
    in_code("Allowance_face", "Cash value's expense allowance: share of the face amount", "NONFORFEITURE_FACE_ALLOWANCE",
            Place(_LAW, "", "NONFORFEITURE_FACE_ALLOWANCE ="), "6g", Place(_LAW, "minimum_cash_values",
                                                                           "np.where(paying, NONFORFEITURE_FACE_ALLOWANCE")),
    in_code("Allowance_premium", "Cash value's expense allowance: share of the net level premium", "NONFORFEITURE_PREMIUM_ALLOWANCE",
            Place(_LAW, "", "NONFORFEITURE_PREMIUM_ALLOWANCE ="), "6g", Place(_LAW, "minimum_cash_values", "+ NONFORFEITURE_PREMIUM_ALLOWANCE *")),
    in_code("Allowance_cap", "Most of that premium that counts, as a share of the face amount", "NONFORFEITURE_PREMIUM_CAP",
            Place(_LAW, "", "NONFORFEITURE_PREMIUM_CAP ="), "6g", Place(_LAW, "minimum_cash_values", "+ NONFORFEITURE_PREMIUM_ALLOWANCE *")),
    *_mortality_tables("Mortality", "Best estimate mortality", "best_estimate", "1", _AS_DECREMENT),
    *_tables("Lapse", "Best estimate lapses", "best_estimate", "lapse", "1", _AS_DECREMENT),
    *_mortality_tables("Statutory mortality", "Mortality of the reserve and the cash value", "statutory", "6d", _IN_RESERVE),
    _RATE_TABLE,
    *_CHOSEN,
)

# ---------------------------------------------------------------------------
# Deferred annuities
# ---------------------------------------------------------------------------

_MYGA, _LAPSE_RULE = "MygaProduct", "standard_projection_surrender_rate"
_CREDITED = "_credited_rates_by_year"


def _lapse_rule(key: str, what: str, field: str, *places: Place) -> Entry:
    """A figure of the lapse formula of VM-22's standard projection that the contract's terms carry."""
    return contract(key, what, f"dynamic_lapse.{field}", Place(_TERMS, "StandardProjectionLapse", f"{field}: float ="), "1f", *places)


def _lapse_figure(key: str, what: str, name: str, set_at: str, text: str) -> Entry:
    """A figure of that formula that the code has."""
    return in_code(key, what, name, Place(_RATES, "", set_at), "1f", Place(_RATES, _LAPSE_RULE, text))


def _minimum_rate(key: str, what: str, name: str, text: str) -> Entry:
    """A figure of Model #805's nonforfeiture interest rate."""
    return in_code(key, what, name, Place(_LAW, "", f"{name} ="), "6j", Place(_LAW, "annuity_nonforfeiture_rate", text))


ANNUITY_RESERVE: Tuple[Entry, ...] = (
    _NAME, _ISSUED,
    _VALUED.also("1b", Place(_POINTS, "valuation_months", "valuation = (pd.to_datetime(")),
    _DURATION,
    policy("date_of_birth", "Owner's date of birth", "2d", Place(_VALUES, "_birth_years", 'given = pd.to_datetime(model_points["date_of_birth"]')),
    _AGE.also("6e, 2d", Place(_LIFE, "_years_to_maturity", '_col(model_points, "issue_age"'),
              Place(_VALUES, "_birth_years", '_col(model_points, "issue_age"')),
    _LIVES,
    policy("single_premium", "Single premium ($)", "2c, 6j", Place(_VALUES, "_single_premium_at_issue", '_col(model_points, "single_premium"'),
           Place(_VALUES, "_starting_nonforfeiture", "built = NONFORFEITURE_SHARE * _col(")),
    policy("account_value", "Account value at the valuation date ($)", "2c", Place(_VALUES, "_project_policy_values", "start = _col(")),
    policy("guarantee_period_years", "Years the credited rate is guaranteed", "1e, 1d", Place(_GUARANTEES, "_guarantee_periods", "guarantee = _col("),
           Place(_GUARANTEES, "_charge_schedules", "guarantee = _col("),
           Place(_LIFE, "_guarantee_duration", 'return _col(model_points, "guarantee_period_years"')),
    policy("renewal", "How the contract renews: a year at a time, or for the same term", "1e",
           Place(_GUARANTEES, "_renewal_design", 'design = model_points["renewal"]')),
    policy("credited_rate", "Credited interest rate", "1c", Place(_RATES, _CREDITED, "current = np.maximum(_col(")),
    policy("minimum_credited_rate", "Lowest interest rate the contract can credit", "1c, 1f, 6e, 6j", Place(_RATES, _CREDITED, "minimum = _col("),
           Place(_RATES, "_standard_projection_lapse", '_col(model_points, "minimum_credited_rate"'), Place(_LIFE, "_carvm_alr", "minimum = _col("),
           Place(_VALUES, "_with_minimum_rate", "given = _col(")),
    policy("has_mva", "A market value adjustment applies (1 = yes)", "1c", Place(_RATES, "_has_adjustment", 'return _col(model_points, "has_mva"')),
    policy("market_rate_at_issue", "Market interest rate the adjustment starts from", "1c", Place(_RATES, "_index_by_year", "rate = _col(")),
    policy("nonforfeiture_rate", "Interest rate of the minimum nonforfeiture amount, of the contract's own", "6j, 6e",
           Place(_VALUES, "_nonforfeiture_rates_by_year", 'given = _col(model_points, "nonforfeiture_rate"'),
           Place(_LIFE, "_carvm_alr", "set_again = ")),
    policy("nonforfeiture_amount", "Minimum nonforfeiture amount at the valuation date ($)", "2c",
           Place(_VALUES, "_starting_nonforfeiture", 'given = pd.to_numeric(model_points["nonforfeiture_amount"]')),
    policy("tax_qualified", "The contract has required minimum distributions (1 = yes)", "2d", Place(_VALUES, "_tax_qualified", "return (_col(")),
    _ENDS_AT,
    policy("annual_premium", "Premium a year, for a contract that takes them ($)", "2c",
           Place(_LIFE, "_life_streams", 'per_policy = _col(model_points, "annual_premium"')),
    _MODE, _PAYING, _PAID_UP,
    policy("valuation_method", "Reserve method of the contract's own", "6e", _OWN_METHOD),
    policy("valuation_plan_type", "Plan type for the valuation interest rate: A, B or C", "1d",
           Place(_LIFE, "_plan_type", 'given = model_points["valuation_plan_type"]')),
    _OWN_RATE, _GENDER, _OTHER_CLASS,
    contract("Expiry_window", "A month without charges follows each guarantee (1 = yes)", "expiry_window", Place(_PRODUCTS, _MYGA, "expiry_window="),
             "1e",
             Place(_GUARANTEES, "_guarantee_periods", "window=expiry & bool(terms.expiry_window)")),
    contract("Free_share", "Share of the account value that can be withdrawn free each year", "free_withdrawal",
             Place(_PRODUCTS, _MYGA, "free_withdrawal="), "2d, 6e",
             Place(_VALUES, "_withdrawal_share_grid", "terms.free_withdrawal"), Place(_LIFE, "_carvm_alr", "free_withdrawal=terms.free_withdrawal")),
    contract("Renewal_term", "A rate set again each year: the term of the market rate it follows (years)", "renewal_crediting.tenor_years",
             Place(_PRODUCTS, _MYGA, "renewal_crediting="), "1c", Place(_RATES, _CREDITED, "tenor = np.where(")),
    contract("Renewal_spread", "A rate set again: what it is below the market rate", "renewal_crediting.spread",
             Place(_PRODUCTS, _MYGA, "renewal_crediting="), "1c",
             Place(_RATES, _CREDITED, "offered = np.maximum(")),
    contract("Adjustment_spread", "Market value adjustment: added to the market rate now", "market_value_adjustment.spread",
             Place(_PRODUCTS, _MYGA, "market_value_adjustment="), "1c", Place(_RATES, "_market_value_adjustment_grid", "rule.spread, left)"),
             Place(_RATES, "_carvm_adjustment_by_year", "rule.spread, left)")),
    contract("Adjustment_term", "Market value adjustment: the market rate's term (years; none: what is left of the guarantee)",
             "market_value_adjustment.tenor_years",
             Place(_TERMS, "MarketValueAdjustment", "tenor_years: Optional[float] ="), "1c",
             Place(_RATES, "_market_value_adjustment_grid", "tenor = left if rule.tenor_years is None"),
             Place(_RATES, "_carvm_adjustment_by_year", "tenor = left if rule.tenor_years is None")),
    in_code("Minimum_share", "Minimum nonforfeiture amount: share of each premium", "NONFORFEITURE_SHARE",
            Place(_VALUES, "", "NONFORFEITURE_SHARE ="), "2c",
            Place(_VALUES, "_project_policy_values", "nf = (nf + NONFORFEITURE_SHARE *"),
            Place(_VALUES, "_starting_nonforfeiture", "built = NONFORFEITURE_SHARE *")),
    in_code("Minimum_charge", "Minimum nonforfeiture amount: charge at the start of each policy year ($)", "NONFORFEITURE_ANNUAL_CHARGE",
            Place(_LAW, "", "NONFORFEITURE_ANNUAL_CHARGE ="), "2c", Place(_VALUES, "_project_policy_values",
                                                                          "NONFORFEITURE_ANNUAL_CHARGE * anniversary"),
            Place(_VALUES, "_starting_nonforfeiture", "(built - NONFORFEITURE_ANNUAL_CHARGE)")),
    _minimum_rate("Rate_step", "Nonforfeiture interest rate: the 5-year Treasury yield is rounded to a multiple of", "ANNUITY_NONFORFEITURE_ROUNDING",
                  "rounded = "),
    _minimum_rate("Rate_reduction", "Nonforfeiture interest rate: what is taken off the 5-year Treasury yield", "ANNUITY_NONFORFEITURE_REDUCTION",
                  "rounded - ANNUITY_NONFORFEITURE_REDUCTION"),
    _minimum_rate("Rate_cap", "Nonforfeiture interest rate: the highest it can be", "ANNUITY_NONFORFEITURE_CAP",
                  "lowest), ANNUITY_NONFORFEITURE_CAP)"),
    _minimum_rate("Rate_floor", "Nonforfeiture interest rate: the lowest it can be", "LOWEST_ANNUITY_NONFORFEITURE_RATE", "lowest = np.where("),
    _minimum_rate("Floor_from", "Nonforfeiture interest rate: first year with that lowest rate", "LOWER_ANNUITY_NONFORFEITURE_FLOOR_FROM",
                  "lowest = np.where("),
    _minimum_rate("Rate_floor_before", "Nonforfeiture interest rate: the lowest it could be in earlier years",
                  "LOWEST_ANNUITY_NONFORFEITURE_RATE_BEFORE_2021",
                  "LOWEST_ANNUITY_NONFORFEITURE_RATE_BEFORE_2021)"),
    contract("Surrender charges", "Surrender charges by policy year, for each guarantee period", "surrender_charges",
             Place(_PRODUCTS, "", "MYGA_SURRENDER_CHARGES ="),
             "1e", Place(_GUARANTEES, "_charge_schedules", "out[rows, : len(schedule)] = schedule")),
    _MORTALITY_MULTIPLE, _IMPROVEMENT,
    _LAPSE_MULTIPLE.also("1f", Place(_RATES, "_standard_projection_lapse", "multiple = np.divide(served, monthly")),
    multiple("Withdrawal_multiple", "Multiple of best estimate partial withdrawals", "partial_withdrawal", "2d",
             Place(_VALUES, "_withdrawal_share_grid", "basis.overlays.get(AssumptionType.PARTIAL_WITHDRAWAL")),
    _lapse_rule("Competitor_spread", "Lapse formula: a competitor's rate over the Treasury rate", "competitor_spread",
                Place(_RATES, "_competitor_rate", "long = market.rate(tenor, months) + rule.competitor_spread")),
    _lapse_rule("Buffer", "Lapse formula: what a competitor must pay over the credited rate before owners react", "buffer",
                Place(_RATES, _LAPSE_RULE, "below = np.maximum(competitor - rule.buffer")),
    _lapse_figure("Market_factor", "Lapse formula: the market factor", "MARKET_FACTOR", "MARKET_FACTOR, POWER_IN_CHARGES",
                  "market_factor = MARKET_FACTOR *"),
    _lapse_figure("Power_in_charges", "Lapse formula: the power of the rate gap during the surrender charges", "POWER_IN_CHARGES",
                  "MARKET_FACTOR, POWER_IN_CHARGES",
                  "power = np.where(in_charges"),
    _lapse_figure("Power_after_charges", "Lapse formula: the power of the rate gap after them", "POWER_AFTER_CHARGES",
                  "MARKET_FACTOR, POWER_IN_CHARGES",
                  "power = np.where(in_charges"),
    _lapse_figure("Loss_sensitivity", "Lapse formula: how much a loss on surrender holds owners back", "LOSS_SENSITIVITY", "LOSS_SENSITIVITY =",
                  "rate_factor = market_factor *"),
    *(_lapse_figure(key, f"Lapse formula: {what}", "GMIR_FACTORS", "GMIR_FACTORS =", "gmir = np.select(") for key, what in (
        ("Low_minimum", "the highest minimum credited rate that counts as low"), ("Middle_minimum", "the highest that counts as middling"),
        ("Low_factor", "times the table's rate, for a low minimum credited rate"), ("Middle_factor", "times the table's rate, for a middling one"),
        ("High_factor", "times the table's rate, for a high one"))),
    _lapse_rule("Lowest_lapse", "Lapse formula: the lowest rate a year", "lowest", Place(_RATES, _LAPSE_RULE, "return np.clip(base * gmir")),
    _lapse_rule("Highest_lapse", "Lapse formula: the highest rate a year", "highest", Place(_RATES, _LAPSE_RULE, "return np.clip(base * gmir")),
    assumption("Reserve_timing", "Reserve held between anniversaries: mean, mid-terminal or interpolated", _TIMING, "6e",
               Place(_LIFE, "_carvm_alr", "held = held_between_anniversaries(reserve_basis.reserve_timing")),
    _USUAL_RATE, _VM22_FROM, _VM22_EXEMPT,
    _MARKET.also("1c, 1f, 6j", Place(_RATES, _CREDITED, "offered = np.maximum("),
                 Place(_RATES, "_market_value_adjustment_grid", "current = market.rate("),
                 Place(_RATES, "_competitor_rate", "long = market.rate("),
                 Place(_VALUES, "_nonforfeiture_rates_by_year", "market.rate(NONFORFEITURE_TENOR")),
    Entry("Treasury yields", "5-year Treasury yield of each past month",
          "`inputs/economic/history/treasury_constant_maturity.csv`",
          (Place(_VALUES, "_annuity_issue_rates", "basis.provider.past_treasury_rate("),),
          "6j"),
    *_mortality_tables("Mortality", "Best estimate mortality", "best_estimate", "1", _AS_DECREMENT),
    *_tables("Lapse", "Lapse formula: the table's rates", "best_estimate", "lapse", "1f",
             Place(_RATES, "_standard_projection_lapse", "base = np.asarray(annual_rates(")),
    *_tables("Withdrawal", "Best estimate partial withdrawals", "best_estimate", "partial_withdrawal", "2d",
             Place(_VALUES, "_withdrawal_share_grid", "AssumptionType.PARTIAL_WITHDRAWAL, model_points, grid")),
    assumption("Required distributions", "The IRS's distribution periods by age, for required minimum distributions",
               "uniform_lifetime.best_estimate", "2d",
               Place(_VALUES, "_withdrawal_share_grid", "required = provider.required_distribution_share("),
               Place("assumptions/required_distributions.py", "required_distribution_share", "period = uniform_lifetime.lookup(")),
    *_mortality_tables("Statutory mortality", "Mortality of the reserve", "statutory", "6e", _IN_RESERVE),
    _RATE_TABLE,
    *_CHOSEN,
)

# ---------------------------------------------------------------------------
# Pensions
# ---------------------------------------------------------------------------

_CERTIFICATES, _PENSION_RATE, _START = "_certificates", "_valuation_interest", "_start_months"
_ALL_LIVES = Place(_PAYMENTS, "_life_rates", "stress = float(basis.overlays.get(")
_PBGC, _PENSION_TABLES, _PUBLISHED = "inputs/tables/pbgc", "assumptions/pension.py", "assumptions/income_annuity.py"


def _segment(number: int, when: str) -> Entry:
    """One of the IRS's three segment rates."""
    return assumption(f"Segment_{number}", f"IRS segment rate for a lump sum's payments {when}", f"plan_basis.segment_rates`, number `{number}", "P6",
                      Place(_PAYMENTS, "_lump_sums", "segment_rates = np.tile("))


PENSION_RESERVE: Tuple[Entry, ...] = (
    _NAME,
    policy("issue_date", "Date of issue of the certificate", "1d, P8", Place(_POINTS, "issue_months", 'issued = month_of("issue_date")'),
           Place(_PENSION, _PENSION_RATE, "issued, bought = ")),
    policy("premium_date", "Date the pension was bought", "P8", Place(_PENSION, _PENSION_RATE, "issued, bought = ")),
    policy("valuation_date", "Valuation date", "P1, P3", Place(_CENSUS, _CERTIFICATES, 'valuation = _dates(model_points, "valuation_date")'),
           Place(_CENSUS, "_increases_to_date", 'valuation = _dates(model_points, "valuation_date")')),
    _DURATION,
    policy("issue_age", "Age at issue, for a member without a date of birth", "P1", Place(_CENSUS, _CERTIFICATES, '_col(model_points, "issue_age"')),
    policy("date_of_birth", "Member's date of birth", "P1", Place(_CENSUS, "_ages_at",
                                                                  'age = _months_between(_dates(model_points, "date_of_birth")')),
    policy("gender", "Member's gender", "P4", Place(_CENSUS, _CERTIFICATES, 'gender = _genders(model_points, "gender"'),
           Place(_PAYMENTS, "_life_rates", "lives = model_points.loc[rows]")),
    policy("collar", "Member's collar: blue, white or all", "P4", Place(_CENSUS, _CERTIFICATES, 'collar = _text(model_points, "collar")'),
           Place(_PAYMENTS, "_life_rates", "lives = model_points.loc[rows]")),
    policy("count", "How many certificates the row stands for", "P4", Place(_CENSUS, _CERTIFICATES, 'count=_col(model_points, "count"')),
    policy("member_status", "Status of the certificate: retired, deferred, beneficiary or certain only", "P1",
           Place(_CENSUS, _CERTIFICATES, 'status = _text(model_points, "member_status")')),
    policy("benefit_monthly", "Pension a month at the valuation date ($)", "P5", Place(_CENSUS, _CERTIFICATES, "benefit = _col(")),
    policy("benefit_increase_rate", "Yearly increase of the pension", "P3",
           Place(_CENSUS, "_increases_to_date", 'return (1.0 + _col(model_points, "benefit_increase_rate"')),
    policy("benefit_start_date", "Date of the first payment", "P2, P8", Place(_CENSUS, _START, 'dated = _dates(model_points, "benefit_start_date")'),
           Place(_PENSION, _PENSION_RATE, "first = _months_between(")),
    policy("certain_period_years", "Years of payments that do not depend on a life", "P5", Place(_CENSUS, _CERTIFICATES, "certain = np.rint(")),
    policy("survivor_percentage", "Share of the pension that a joint annuitant keeps", "P5",
           Place(_CENSUS, _CERTIFICATES, '("survivor_percentage", 0.0)')),
    policy("joint_gender", "Joint annuitant's gender", "P4", Place(_CENSUS, _CERTIFICATES, 'joint_gender = _genders(model_points, "joint_gender"')),
    policy("joint_date_of_birth", "Joint annuitant's date of birth", "P1",
           Place(_CENSUS, "_ages_at", 'joint = _months_between(_dates(model_points, "joint_date_of_birth")')),
    policy("married", "Chance that a member not yet in payment has a spouse", "P4",
           Place(_CENSUS, _CERTIFICATES, '("married", terms.married_share)')),
    policy("preretirement_survivor_percentage", "Share of the pension paid to the spouse if the member dies before it begins", "P5",
           Place(_CENSUS, _CERTIFICATES, '("preretirement_survivor_percentage", terms.preretirement_survivor_share)')),
    policy("earliest_retirement_age", "Earliest age the pension can begin at", "P2", Place(_CENSUS, _START, "earliest_age = _given(")),
    policy("unreduced_retirement_age", "Age from which it is paid in full", "P2", Place(_CENSUS, _START, "unreduced_age = _given(")),
    policy("normal_retirement_age", "Latest age it begins at", "P2, P8", Place(_CENSUS, _START, "normal_age = _col("),
           Place(_PENSION, _PENSION_RATE, "normal = np.maximum(")),
    policy("expected_retirement_age", "Age the member is expected to retire at", "P2",
           Place(_CENSUS, "_expected_ages", "expected = np.where(needed, _col(")),
    policy("early_retirement_reduction", "Reduction for each year the pension begins early", "P3",
           Place(_CENSUS, "_early_factors", "reduction = _col(")),
    policy("lump_sum_share", "Chance that the member takes a lump sum", "P6",
           Place(_CENSUS, _CERTIFICATES, 'lump_sum_share=np.where(deferred, shares["lump_sum_share"]')),
    policy("single_premium", "Single premium of a certificate bought at the valuation date ($)", "P9",
           Place("projection/engine/payout.py", "_single_premium", '_col(model_points, "single_premium"')),
    policy("contract_premium", "Premium of the whole contract the certificate is part of ($)", "P8",
           Place(_PENSION, _PENSION_RATE, '_col(model_points, "contract_premium"')),
    policy("valuation_interest_rate", "Valuation interest rate of the certificate's own", "P8", Place(_PENSION, _PENSION_RATE, "given = _col(")),
    policy("valuation_method", "Reserve method of the certificate's own", "P7", _OWN_METHOD),
    _OTHER_CLASS,
    multiple("Mortality_multiple", "Multiple of best estimate mortality", "mortality", "P4", _ALL_LIVES),
    _IMPROVEMENT.also("P4", _ALL_LIVES),
    contract("Married_share", "Share of members not yet in payment who have a spouse, when the file does not say", "married_share",
             Place(_TERMS, "PayoutAnnuityTerms", "married_share: float ="),
             "P4", Place(_CENSUS, _CERTIFICATES, '("married", terms.married_share)')),
    contract("Spouse_gap", "Years a husband is older than his wife, when the file has no date of birth", "spouse_age_gap_years",
             Place(_TERMS, "PayoutAnnuityTerms", "spouse_age_gap_years: float ="), "P1", Place(_CENSUS, "_ages_at", "gap = np.where(")),
    contract("Usual_preretirement_share", "Share of the pension paid to a spouse if the member dies before it begins, when the file does not say",
             "preretirement_survivor_share", Place(_TERMS, "PayoutAnnuityTerms", "preretirement_survivor_share: float ="), "P5",
             Place(_CENSUS, _CERTIFICATES, '("preretirement_survivor_percentage", terms.preretirement_survivor_share)')),
    assumption("Plan_interest", "Interest rate of an actuarially equivalent early pension", "plan_basis.equivalence_interest", "P3",
               Place(_CENSUS, "_early_factors", "value = _annuity_values_by_age(plan.mortality, plan.equivalence_interest)")),
    _segment(1, "in the first 5 years"), _segment(2, "in the next 15 years"), _segment(3, "in later years"),
    assumption("Retirement_choice", "When the reserve has a pension begin that has not: greatest value, normal or expected age",
               "deferred_retirement_age.statutory", "P7",
               Place(_PENSION, "_statutory_reserve", "reserve_basis.deferred_retirement_age"),
               Place(_PENSION, "_retirement_window", 'if choice == "expected"')),
    in_code("Jumbo_from", "Premium from which a contract has the valuation rate of the day ($)", "JUMBO_CONSIDERATION",
            Place(_PUBLISHED, "", "JUMBO_CONSIDERATION ="), "P8",
            Place(_PUBLISHED, "income_annuity_valuation_rate", "jumbo = ")),
    _VM22_FROM, _VM22_EXEMPT,
    _MARKET.also("P6", Place(_PAYMENTS, "_lump_sums", "segment_rates = segment_rates + basis.market.rate(")),
    *_mortality_tables("Mortality", "Best estimate mortality", "best_estimate", "P4",
                       Place(_PAYMENTS, "_life_rates", "q = basis.provider.rate_grid(")),
    *_mortality_tables("Statutory mortality", "Mortality of the reserve", "statutory", "P7",
                       Place(_PENSION, "_statutory_reserve", "rates = _life_rates(")),
    Entry("Pension sizes", "PBGC Table I: which pensions are low, medium and high, by year", f"`{_PBGC}/retirement_rate_categories.csv`",
          (Place(_PENSION_TABLES, "expected_retirement_age", "size = np.select("),), "P2"),
    Entry("Expected ages", "PBGC Tables II-A to II-C: expected retirement ages", f"`{_PBGC}/expected_retirement_ages.csv`",
          (Place(_PENSION_TABLES, "expected_retirement_age", "expected = ages[size, row, column]"),), "P2"),
    Entry("Plan mortality", "IRS unisex mortality that plans convert pensions on", "`inputs/tables/irs/static_mortality_2027.csv`",
          (Place(_CENSUS, "_early_factors", "value = _annuity_values_by_age(plan.mortality"), Place(_PAYMENTS, "_lump_sums", "monthly = np.repeat(")),
          "P3, P6"),
    Entry("Rates by quarter", "NAIC valuation interest rates by quarter of purchase and bucket",
          "`inputs/tables/naic/vm_v_quarterly_rates.csv`", (Place(_PUBLISHED, "income_annuity_valuation_rate", "by_quarter = "),), "P8"),
    in_code("Rate buckets", "Which bucket of those rates is for which age and period", "VALUATION_RATE_BUCKETS",
            Place(_PUBLISHED, "", "VALUATION_RATE_BUCKETS ="), "P8",
            Place(_PUBLISHED, "valuation_rate_bucket", "return VALUATION_RATE_BUCKETS[row, column]")),
    Entry("Rates by day", "NAIC valuation interest rates by day of purchase, for contracts of that size",
          "`inputs/tables/naic/vm_v_daily_rates.csv`", (Place(_PUBLISHED, "income_annuity_valuation_rate", "by_day = "),), "P8"),
    *_CHOSEN,
)

# ---------------------------------------------------------------------------
# Long-term care
# ---------------------------------------------------------------------------

_DESIGN, _CURVES, _CLAIM_TABLES = "_build_benefit_design", "projection/claim_curves.py", "core/claim_tables.py"
_ON_BASIS = Place("projection/engine/reserving.py", "_valuation_inputs", "streams = _morbidity_streams(")
_RESTRESSED = Place(_CLAIM_TABLES, "restressed", "multiple = ")


def _claim_rates(sheet: str, what: str, kind: str, name: str) -> Entry:
    """A table of what ends claims, or the continuance table it comes from."""
    return assumption(sheet, what, f"tables.{kind}.{name}`. Without it: `tables.{kind}.continuance` and `tables.{kind}.recovery", "3a",
                      Place(_PROVIDERS, "_TableProvider.claim_tables", "recovery, mortality = (self.library.table("),
                      Place(_CLAIM_TABLES, "claim_tables_from_rates", "continuance[..., 1:] = np.cumprod("))


_LTC_POLICIES = (
    _NAME, _ISSUED, _VALUED, _DURATION,
    _AGE.also("2", Place("projection/engine/morbidity_streams.py", "", '_col(model_points, "issue_age"')),
    _GENDER, _UNDERWRITING,
    _LIVES.also("3c", Place(_CLAIMS, "_open_claim_arrays", "lives = np.where(")),
    _MODE, _PREMIUM, _PAYING,
    policy("benefit_monthly", "Benefit a month at issue ($)", "3", Place(_CLAIMS, _DESIGN, "benefit_monthly=_col(")),
    policy("elimination_period_months", "Months on claim before benefits begin", "3", Place(_CLAIMS, _DESIGN, "elimination=_col(")),
    policy("benefit_period_months", "Months of benefits the policy has in all (blank: for life)", "3",
           Place(_CLAIMS, _DESIGN, "benefit_period=_col(")),
    policy("inflation_rider", "Yearly increase of the benefit", "3", Place(_CLAIMS, _DESIGN, "factor = (1.0 + _col(")),
    policy("status", "Status: active, or on claim", "3c", Place(_ACTIVE, "_on_claim_at_start", 'return model_points["status"]')),
    policy("claim_duration_months", "Months a policy on claim has been on it", "3c", Place(_CLAIMS, _DESIGN, "open_duration = np.where(")),
    policy("elimination_once_per_lifetime", "The elimination period is served once only (1 = yes)", "4b",
           Place(_CLAIMS, "_benefit_pool_terms", "once = _col(")),
    policy("benefit_restoration_months", "Months off claim that restore the whole benefit period (blank: never)", "4b",
           Place(_CLAIMS, "_benefit_pool_terms", "restoration = _col(")),
    _ENDS_AT, _OTHER_CLASS,
)


def _ltc_basis(of: str, kind: str, words: str) -> Tuple[Entry, ...]:
    """What the projection's and the reserve's assumptions both have: on the best estimate basis, or on the statutory one."""
    def cell(name: str) -> str:
        return f"{of}_{name[0].lower()}{name[1:]}" if of else name

    def sheet(name: str) -> str:
        return f"{of} {name[0].lower()}{name[1:]}" if of else name

    def times(name: str, what: str, setting_name: str, step: str, *places: Place) -> Entry:
        if of:                                                                              # a block's multiples are on its best estimate alone
            return Entry(cell(name), f"{words}: multiple of {what}",
                         f"`overlays` of the statutory `amw.core.Basis`: `{setting_name}`. A company has none",
                         places, step)
        return multiple(cell(name), f"{words}: multiple of {what}", setting_name, step, *places)

    read = (_AS_DECREMENT, *([_ON_BASIS] if of else []))
    kinds = Place(_CLAIM_TABLES, "policy_labels", "return _nearest_label(")
    decrements = (("Mortality table", "active life mortality", "mortality"), ("Lapse table", "lapses", "lapse"),
                  ("Incidence table", "claim incidence", "incidence"))
    return (
        times("Mortality_multiple", "active life mortality", "mortality", "1", _MULTIPLIED),
        Entry(cell("Improvement"), f"{words}: faster improvement in mortality than the table's, a year",
              "`mortality_improvement` of the statutory `amw.core.Basis`. A company has none" if of else _IMPROVEMENT.set_in, _IMPROVEMENT.places,
              "1"),
        times("Lapse_multiple", "lapses", "lapse", "1", _MULTIPLIED),
        times("Incidence_multiple", "claim incidence", "incidence", "1", _MULTIPLIED),
        times("Reclaim_multiple", "incidence for lives who have had benefits before", "reclaim", "4",
              Place("projection/engine/recovery.py", "_roll_forward_states", "basis.overlays.get(AssumptionType.RECLAIM")),
        Entry(cell("Last_age"), f"{words}: last age of the mortality table, after which coverage ends",
              f"Assumption set, manifest.json: `tables.{kind}.mortality`, its last age",
              (Place(_ACTIVE, "_maturity_ages", "age = provider.last_table_age("),), "2"),
        times("Recovery_multiple", "claim recovery", "claim_recovery", "3a", Place(_CURVES, "build_claim_curves", "recovery, mortality = (float("),
              _RESTRESSED),
        times("Claim_mortality_multiple", "claim mortality", "claim_mortality", "3a",
              Place(_CURVES, "build_claim_curves", "recovery, mortality = (float("), _RESTRESSED),
        *(Entry(sheet(name), f"{words}: {what}, and the factors the rates are multiplied by",
                f"Assumption set, manifest.json: `tables.{kind}.{table}` and `tables.{kind}.modifiers.{table}`", (*read, _READ_TABLE, _READ_FACTOR),
                "1")
          for name, what, table in decrements),
        Entry(sheet("Claim kinds"), f"{words}: what the claim tables are by, and so the column a policy reads",
              f"Assumption set: the headings of the `tables.{kind}` claim tables",
              (kinds,), "3a"),
        _claim_rates(sheet("Claim recovery"), f"{words}: monthly rates of recovery on claim", kind, "claim_recovery"),
        _claim_rates(sheet("Claim mortality"), f"{words}: monthly rates of death on claim", kind, "claim_mortality"),
    )


def _expense(key: str, what: str, name: str, *places: Place) -> Entry:
    """A figure of the policy expense: the block's own, or else the assumption set's."""
    return Entry(key, what,
                 f"company.json, the block's `policy_expense`: `{name}`. Without one: assumption set, manifest.json: "
                 f"`policy_expense.best_estimate.{name}`", places, "5")


_BEST_INTEREST = assumption("Interest", "Interest rate for present values of the best estimate", "interest.best_estimate", "7",
                            Place("reporting/summary.py", "present_values", "v = "),
                            Place("core/discount.py", "DiscountCurve._rate_at", "float(self.annual_rate)"))

LTC_PROJECTION: Tuple[Entry, ...] = (
    *_LTC_POLICIES, _BEST_INTEREST, *_ltc_basis("", "best_estimate", "Best estimate"),
    multiple("Payment_multiple", "Multiple of the benefits paid and the lives on claim", "continuance", "3",
             Place(_CURVES, "build_claim_curves", "continuance=continuance * float("),
             Place(_CLAIMS, "_open_claim_arrays", "on_claim = float(")),
    _expense("Expense_per_policy", "Expense a policy, a year ($)", "per_policy",
             Place(_CASH_FLOWS, "_policy_expense_monthly", "return policy_expense.per_policy")),
    _expense("Expense_inflation", "Yearly increase of the expense a policy", "inflation",
             Place(_CASH_FLOWS, "_policy_expense_monthly", "return policy_expense.per_policy")),
    _expense("Commission_rate", "Renewal commissions and premium taxes, as a share of premium", "share_of_premium",
             Place(_CASH_FLOWS, "_project_premium_and_expenses", "commission = policy_expense.share_of_premium")),
    _expense("Claim_expense_rate", "Expense of settling claims, as a share of benefits", "share_of_claims",
             Place(_CASH_FLOWS, "_project_premium_and_expenses", "claim_expense = policy_expense.share_of_claims")),
    _expense("Expense_years", "Years from the expense's own dollars to the valuation date", "base_year",
             Place(_CASH_FLOWS, "_policy_expense_monthly", "years = years + (valuation")),
)

LTC_RESERVE: Tuple[Entry, ...] = (
    *_LTC_POLICIES, _BEST_INTEREST, *_ltc_basis("", "best_estimate", "Best estimate"),
    assumption("Statutory_interest", "Valuation interest rate", "interest.statutory", "6, 7",
               Place("projection/engine/reserving.py", "_valuation_inputs", "discount=reserve_basis.discount"),
               Place("core/discount.py", "DiscountCurve._rate_at", "float(self.annual_rate)")),
    assumption("Usual_method", "Reserve method for a policy that does not name its own", "valuation_method.statutory", "6b", _USUAL_METHOD),
    *_ltc_basis("Statutory", "statutory", "Reserve"),
    assumption("Statutory claim cost", "Expected cost of claims a month for each active life", "tables.statutory.claim_cost", "6c",
               Place("projection/engine/reserving.py", "_claim_cost_outgo", "claim_cost = reserve_basis.provider.claim_cost_grid("),
               Place(_PROVIDERS, "_TableProvider.claim_cost_grid", "table = self.library.table(")),
    policy("valuation_method", "Reserve method of the policy's own", "6b", _OWN_METHOD),
    *_CHOSEN,
)

__all__ = ["ANNUITY_RESERVE", "LTC_PROJECTION", "LTC_RESERVE", "PENSION_RESERVE", "WHOLE_LIFE_RESERVE"]
