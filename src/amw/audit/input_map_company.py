"""
amw.audit.input_map_company
===========================
**The input map of the asset and company workbooks: every input of the bond, capital, statement and dividend workbooks.**

Inputs : none: it is a list.
Calc   : none.
Outputs: `BOND_VALUES`, `US_CAPITAL`, `BERMUDA_CAPITAL`, `US_STATEMENTS`, `BERMUDA_STATEMENTS`, `US_DIVIDENDS` and `BERMUDA_DIVIDENDS`: an `Entry` for
         each input, in the order of the workbook's sheets.

The capital, statement and dividend workbooks start from what the run gives a block: its reserves, cash flows and assets by date. Those entries say
how the engine works the figure out, with the line that does. The policy and bond workbooks work most of them out again.

Upstream  : `input_map` (`Entry`, and the functions that make one), `engine_code` (`Place`).
Downstream: the workbooks' `Input map` sheets.
Back-trace: `docs/guide.md`; `inputs/companies/README.md` has every setting of a company, and `docs/data-dictionary.md` every column of
            an asset file.
"""

from __future__ import annotations

from typing import Tuple

from .engine_code import Place
from .input_map import Entry, asset, block_setting, from_run, in_code, setting, shown

_BONDS, _HOLDINGS, _MARKETS, _ASSET_ROWS = "assets/bonds.py", "assets/engine/holdings.py", "assets/economics.py", "assets/engine/frame.py"
_RBC, _RBC_ASSETS, _RBC_ITEMS, _LIMITS = "runner/rbc.py", "assets/rbc.py", "projection/engine/rbc_items.py", "runner/admitted_assets.py"
_BSCR, _BSCR_ASSETS, _BSCR_LIABILITY, _RATINGS = "runner/bscr.py", "assets/bscr.py", "runner/bscr_liability.py", "assets/ratings.py"
_ALM, _TAX, _RETURN, _ASSET_TAX, _TAX_ITEMS = ("runner/alm.py", "runner/income_tax.py", "core/income_tax.py", "assets/engine/income_tax.py",
                                               "projection/engine/tax_items.py")
_STATEMENTS, _PAYABLE = "runner/statements.py", "runner/distributable.py"
_CASH_FLOWS, _VALUES, _PAYMENTS = "projection/engine/cashflows.py", "projection/engine/policy_values.py", "projection/engine/payout_streams.py"

_SCENARIO, _YEAR_END = shown("Scenario", "Economic scenario shown"), shown("Year_end", "Year-end shown")
_BUSINESS = shown("Business", "Business shown: a block, or the company")

# ---------------------------------------------------------------------------
# Bonds
# ---------------------------------------------------------------------------

_CALLS, _SCHEDULE, _VALUE, _YIELD = "call_months", "bond_schedule", "market_value_path", "_project_holdings"


def _bond(column: str, what: str, step: str, *places: Place) -> Entry:
    return asset(f"Bonds.{column}", what, column, step, *places)


BOND_VALUES: Tuple[Entry, ...] = (
    _bond("asset_id", "Name of the bond", "A11", Place(_ASSET_ROWS, "_holding_frame", '"asset_id": np.repeat(')),
    _bond("rating", "Credit rating, which gives the spread and the default rate", "A3, A4",
          Place(_BONDS, _VALUE, "r = scenario.spot(t, tenors) + scenario.spread(t, rating)"),
          Place(_HOLDINGS, _YIELD, 'surv = default_survival_grid(rows["rating"]')),
    _bond("par", "Par outstanding at the valuation date ($)", "A1", Place(_BONDS, _SCHEDULE, 'par = bonds["par"]')),
    _bond("coupon_rate", "Coupon rate a year", "A1", Place(_BONDS, "interest_earned", 'return before * bonds["coupon_rate"]'),
          Place(_BONDS, _SCHEDULE, 'rate = bonds["coupon_rate"]')),
    _bond("maturity_months", "Months to maturity", "A1", Place(_BONDS, "coupon_dates", 'maturity = bonds["maturity_months"]'),
          Place(_BONDS, _SCHEDULE, 'maturity = bonds["maturity_months"]')),
    _bond("coupon_interval_months", "Months between coupons", "A1", Place(_BONDS, "first_coupon_months",
                                                                          'interval = bonds["coupon_interval_months"]')),
    _bond("months_to_next_coupon", "Months to the next coupon", "A1", Place(_BONDS, "first_coupon_months", 'given = bonds["months_to_next_coupon"]')),
    _bond("amortization", "How the par is repaid: bullet, sinking fund or level", "A1",
          Place(_BONDS, _SCHEDULE, 'bonds["amortization"].astype(str)')),
    _bond("sinking_fund_start_months", "Month a sinking fund starts", "A1", Place(_BONDS, _SCHEDULE, 'start = bonds["sinking_fund_start_months"]')),
    _bond("sinking_fund_rate", "Share of the par a sinking fund repays each year", "A1",
          Place(_BONDS, _SCHEDULE, 'sf_rate = bonds["sinking_fund_rate"]')),
    _bond("spread_adjustment", "The bond's own spread over its rating's", "A3",
          Place(_HOLDINGS, "_project_bonds", "adj = spread_adjustments(bonds)")),
    _bond("call_type", "Whether the issuer can call it", "A1", Place(_BONDS, _CALLS, 'fixed = (bonds["call_type"]')),
    _bond("first_call_months", "Month it can first be called", "A1", Place(_BONDS, _CALLS, 'first = bonds["first_call_months"]')),
    _bond("call_price", "Call price at the first call, for $1 of par", "A1", Place(_BONDS, "call_price_grid", 'price = bonds["call_price"]')),
    _bond("par_call_months", "Month from which it is called at par", "A1", Place(_BONDS, "call_price_grid", 'par_call = bonds["par_call_months"]')),
    _bond("call_month", "Month it is called, when that is settled", "A1", Place(_BONDS, _CALLS, 'override = bonds["call_month"]')),
    _bond("book_value", "Book value at the valuation date ($)", "A2", Place(_HOLDINGS, _YIELD,
                                                                            'solve_purchase_yield_monthly(cf_local, rows["book_value"]')),
    _bond("purchase_yield", "Yield it was bought at, when that is known", "A2", Place(_HOLDINGS, _YIELD, 'given = rows["purchase_yield"]')),
    setting("Curves", "Risk-free interest rates of each scenario, by month and term", "scenarios", "A3",
            Place(_MARKETS, "EconomicScenario.spot", "row = self.spot_rates[")),
    setting("Spreads", "Credit spreads of each scenario, by month and rating", "scenarios", "A3",
            Place(_MARKETS, "EconomicScenario.spread", "path = self._of_rating(self.spreads")),
    setting("Default rates", "Default rates of each scenario, by month and rating", "scenarios", "A4",
            Place(_MARKETS, "EconomicScenario.annual_default_rate", "path = self._of_rating(self.default_rates")),
    setting("Scenarios", "Names of the economic scenarios", "scenarios", "A12",
            Place("runner/company_files.py", "read_scenarios", "return shifted_scenarios(")),
    in_code("Rating scale", "Ratings in either notation, and the letter a notched one falls back to", "RATING_SCALE",
            Place(_RATINGS, "", "RATING_SCALE = "), "A3",
            Place(_MARKETS, "EconomicScenario._of_rating", "found = values.get(standard_rating(rating)")),
    _SCENARIO, shown("Bond", "Bond shown month by month"), shown("Valuation_month", "Month it is valued at"),
    setting("Call_threshold", "Saving that makes a call worth it to the issuer, as a share of the call price", "prepayment.call_threshold", "A1",
            Place(_BONDS, _CALLS, "worth_calling = straight_value >")),
)

# ---------------------------------------------------------------------------
# What a negative IMR and deferred tax count for: capital, statements and dividends
# ---------------------------------------------------------------------------

_COUNTS = "AdmissionRules.apply"
_TAX_LIMITS = Place(_TAX, "", "DEFERRED_TAX_LIMITS = ")


def _tax_limit(key: str, what: str, text: str) -> Entry:
    """One of SSAP 101's limits on deferred tax."""
    return in_code(key, what, "DEFERRED_TAX_LIMITS", _TAX_LIMITS, "T7", Place(_LIMITS, "admitted_deferred_tax", text))


_WHAT_COUNTS = (
    setting("Imr_limited", "A negative IMR counts only in part (yes or no)", "imr_limits", "T9",
            Place(_LIMITS, _COUNTS, "if self.imr_limits is not None:")),
    setting("Imr_share", "Most of surplus that a negative IMR can count for", "imr_limits.admitted_share", "T9",
            Place(_LIMITS, "ImrLimits.nonadmitted", "counted = np.minimum(asset, self.admitted_share")),
    setting("Imr_ratio", "RBC ratio above which a negative IMR counts", "imr_limits.min_rbc_ratio", "T9",
            Place(_LIMITS, "ImrLimits.nonadmitted", "> self.min_rbc_ratio")),
    _tax_limit("Tax_ratio_3y", "RBC ratio above which 3 years of deferred tax counts", "admitted = np.where(np.asarray(rbc_ratio) > above"),
    _tax_limit("Tax_share_3y", "Most of surplus that 3 years of deferred tax can count for", "counted = np.minimum(np.maximum(soon, 0.0), share"),
    _tax_limit("Tax_ratio_1y", "RBC ratio above which 1 year of deferred tax counts", "admitted = np.where(np.asarray(rbc_ratio) > above"),
    _tax_limit("Tax_share_1y", "Most of surplus that 1 year of deferred tax can count for", "counted = np.minimum(np.maximum(soon, 0.0), share"),
    Entry("Ratio_given", "RBC ratio used for these limits (0: the one worked out)", "`amw.runner.project_alm`: `rbc_ratio`. A company has none",
          (Place(_LIMITS, _COUNTS, "ratio = ratio_of if self.rbc_ratio is None"),), "R7"),
)
_BY_ASSET = "each block's assets, projected one by one"
_BOOK = Place(_ASSET_ROWS, "_holding_frame", "AssetBalance.BOOK_VALUE.value: (g.book * alive)")
_MARKET = Place(_ASSET_ROWS, "_holding_frame", "AssetBalance.MARKET_VALUE.value: (g.mv * alive)")
_DEFERRED = Place(_TAX, "_deferred_tax", "deferred = rate * (")
_REVERSING = Place(_TAX, "_deferred_tax", "out[column] = rate * (")
_COUNTED_TAX = Place(_LIMITS, _COUNTS, "rows[DEFERRED_TAX].to_numpy(dtype=float), [rows[c]")
_IMR = Place("assets/engine/sales.py", "_imr_balances", '"holdings": imr_columns(')


def _sizes(step_place: Place) -> Tuple[Entry, ...]:
    """The sizes to try a block at, on both capital workbooks."""
    return (
        Entry("Size", "Size of each block, as a multiple of what it is",
              "company.json, a what-if's `size`. The Company page of the dashboard sets it too", (step_place,), "C3"),
        shown("Sized_block", "Block to try at other sizes"),
        Entry("Sizes", "Sizes to try the chosen block at, as multiples of what it is", "`amw.runner.size_sensitivity`: `sizes`",
              (Place("runner/diversification.py", "size_sensitivity", "one = scale(parts[block], float(size))"), step_place), "V4"))


def _assets(charged: Tuple[Place, ...], names: Place, step: str, *more: Entry) -> Tuple[Entry, ...]:
    """What the sheet `Assets` says of each holding, and `more` that only one regime's asset charge reads. The purchase templates say it of what is
    bought."""
    def own(column: str, what: str, *places: Place) -> Entry:
        return Entry(f"Assets.{column}", what, f"Asset file: column `{column}`. Of what is bought: the purchase template's", places, step)
    return (
        Entry("Assets.block", "Block that holds the asset", "company.json: `blocks`, each with its `assets`",
              (Place("runner/company.py", "_BlockTask.run", "alm = project_alm(liability, block.assets"),), step),
        own("asset_id", "Name of the asset", Place(_RBC_ASSETS, "asset_rows", "held = coerce_assets(inventory)")),
        own("asset_class", "Class of the asset", *charged),
        own("sector", "Sector: a government bond has no charge", *charged), own("rating", "Credit rating", *charged),
        own("issuer", "Issuer, for the charge on large exposures", names),
        Entry("Assets.names", "How many names the row stands for",
              "Worked out when the workbook is written: a block's smaller holdings are added up in one row"),
        *more)


_SCALE = Place(_RATINGS, "", "RATING_SCALE = ")

# ---------------------------------------------------------------------------
# US capital
# ---------------------------------------------------------------------------

_INSURANCE, _HEALTH, _BUSINESS_RISK, _ASSETS_RISK, _TESTS, _EXPOSED = (
    "_insurance_risk", "_health_risk", "_interest_and_business_risk", "_asset_risk", "_with_capital", "liability_exposures")
_CLASSIFIED = Place(_RBC_ASSETS, "_classified", "for asset_id, cls, rating, sector, given in zip(")
_NAIC_FACTORS = "inputs/tables/naic/life_rbc_factors.csv"


def _naic(group: str, what: str, step: str, *places: Place) -> Entry:
    """A group of the NAIC's factors, those of the year-end `rbc.year` names, or else the valuation's."""
    return Entry(f"Factors.{group}", what, f"`{_NAIC_FACTORS}`: group `{group}`", places, step)


def _charged(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """What a block is charged on at a year-end, from its run."""
    return from_run(f"Liabilities.{column}", what, how, set_at, step, *places)


def _rule(key: str, what: str, name: str, step: str, *places: Place) -> Entry:
    return setting(key, what, f"rbc.{name}", step, *places)


US_CAPITAL: Tuple[Entry, ...] = (
    _SCENARIO, _YEAR_END, *_sizes(Place(_RBC, "scale_rbc", "exposures[amounts] = exposures[amounts] * size")),
    _rule("Tax_rate", "Tax rate that comes off the charges", "tax_rate", "R3, R4, R5", Place(_RBC, _INSURANCE, "after = 1.0 - rules.tax_rate"),
          Place(_RBC, _BUSINESS_RISK, "after = 1.0 - rules.tax_rate"), Place(_RBC, _ASSETS_RISK, "charges - rules.tax_rate")),
    _rule("Target_ratio", "Target: capital as a multiple of the authorized control level", "target_ratio", "R6",
          Place(_RBC, _TESTS, 'out["required_capital"] = rules.target_ratio')),
    _rule("Company_issuers", "Number of bond issuers (0: counted on the sheet Assets)", "issuers", "R5",
          Place(_RBC, "combine_rbc", 'x["issuers"] = float(rules.issuers)'),
          Place(_RBC, _ASSETS_RISK, "size = np.where(np.isnan(issuers)")),
    _rule("Premiums_flexible", "Life insurance premiums can be changed within five years (yes or no)", "pricing_flexibility", "R3",
          Place(_RBC, _EXPOSED, '"amount_at_risk_flexible": at_risk *')),
    _rule("Adequacy_opinion", "The actuarial opinion on asset adequacy is unqualified (yes or no)", "asset_adequacy_opinion", "R4",
          Place(_RBC, _BUSINESS_RISK, 'group = "interest_with_opinion" if rules.asset_adequacy_opinion')),
    _rule("Company_at_risk", "The whole company's net amount at risk, if more than these blocks' ($)", "company_amount_at_risk", "R3",
          Place(_RBC, _INSURANCE, "size = np.maximum(flexible + fixed, rules.company_amount_at_risk")),
    _rule("Company_longevity", "The whole company's payout annuity reserves, if more than these blocks' ($)", "company_longevity_reserve", "R3",
          Place(_RBC, _INSURANCE, "longevity = after * reserve *")),
    *_WHAT_COUNTS,
    *(in_code(key, f"Level of action, as a multiple of the authorized control level: {what}", "ACTION_LEVELS", Place(_RBC, "", "ACTION_LEVELS"), "R6",
              Place(_RBC, _TESTS, "for multiple, name in reversed(ACTION_LEVELS)"))
      for key, what in (("Level_mandatory", "mandatory control"), ("Level_authorized", "authorized control"),
                        ("Level_regulatory", "regulatory action"),
                        ("Level_company", "company action"))),
    in_code("Trend_below", "Multiple below which the trend test applies", "TREND_TEST_BELOW", Place(_RBC, "", "TREND_TEST_BELOW"), "R6",
            Place(_RBC, _TESTS, "action[(capital < TREND_TEST_BELOW")),
    in_code("Trend_floor", "Multiple under which the trend test calls for action", "TREND_TEST_FLOOR", Place(_RBC, "", "TREND_TEST_BELOW"), "R6",
            Place(_RBC, _TESTS, "action[(capital < TREND_TEST_BELOW")),
    in_code("Interest_share_limit", "Interest rate risk's share of the risks above which annuities need cash flow testing", "INTEREST_SHARE_LIMIT",
            Place(_RBC, "", "INTEREST_SHARE_LIMIT"), "R6",
            Place(_RBC, _TESTS, "> INTEREST_SHARE_LIMIT")),
    in_code("Interest_stress", "Times the annuities' interest rate risk that is added for the other test", "INTEREST_STRESS",
            Place(_RBC, "", "INTEREST_STRESS"), "R6", Place(_RBC, _TESTS, "INTEREST_STRESS *")),
    _naic("bond", "Bonds, by NAIC designation", "R1", Place(_RBC_ASSETS, "_classified", 'out["factor"] = ')),
    _naic("clo", "Collateralized loan obligations, by NAIC designation", "R1", Place(_RBC_ASSETS, "_classified", 'out["factor"] = ')),
    _naic("mortgage", "Commercial mortgage loans, by category", "R1", Place(_RBC_ASSETS, "_classified", 'out["factor"] = ')),
    _naic("cash", "Cash", "R1", Place(_RBC_ASSETS, "_classified", 'out["factor"] = ')),
    _naic("issuer_size", "What the bond charge is multiplied by for the number of issuers", "R5",
          Place(_RBC, _ASSETS_RISK, "size = np.where(np.isnan(issuers)")),
    _naic("concentration_cap", "Most that a large exposure is charged, both times together", "R1",
          Place(_RBC_ASSETS, "asset_risk", 'factors.factor("concentration_cap")'),
          Place(_RBC_ASSETS, "_largest_exposures", "extra = np.clip(")),
    _naic("callable", "Share charged of what callable assets are worth over their call price", "R1",
          Place(_RBC_ASSETS, "asset_risk", 'factors.factor("callable")')),
    _naic("life_flexible", "Net amount at risk, when premiums can be changed", "R3", Place(_RBC, _INSURANCE, "mortality = after * (flexible *")),
    _naic("life_not_flexible", "Net amount at risk, when premiums cannot be changed", "R3",
          Place(_RBC, _INSURANCE, "mortality = after * (flexible *")),
    _naic("longevity", "Payout annuity reserves", "R3", Place(_RBC, _INSURANCE, "longevity = after * reserve *")),
    _naic("longevity_correlation", "Correlation of longevity with mortality", "R3",
          Place(_RBC, "insurance_total", 'factors.factor("longevity_correlation")')),
    _naic("ltc_premium", "Long-term care premium", "R3", Place(_RBC, _HEALTH, "care = (premium *")),
    _naic("ltc_claims", "Long-term care claims, for a block with premiums", "R3", Place(_RBC, _HEALTH, "by_claims = np.where(premium > 0")),
    _naic("ltc_claims_no_premium", "Long-term care claims, for a block without", "R3", Place(_RBC, _HEALTH, "by_claims = np.where(premium > 0")),
    _naic("ltc_claim_reserve", "Long-term care claim reserve", "R3", Place(_RBC, _HEALTH, 'factors.factor("ltc_claim_reserve")')),
    _naic("disease_premium", "Specified disease premium", "R3", Place(_RBC, _HEALTH, 'factors.factor("disease_premium")')),
    _naic("disease_flat", "Specified disease: an amount for having any ($)", "R3", Place(_RBC, _HEALTH, 'factors.factor("disease_flat")')),
    _naic("disease_claim_reserve", "Specified disease claim reserve", "R3", Place(_RBC, _HEALTH, 'factors.factor("disease_claim_reserve")')),
    _naic("interest", "Interest rate risk, by how freely owners can surrender", "R4", Place(_RBC, _BUSINESS_RISK, "annuities = after * sum("),
          Place(_RBC, _BUSINESS_RISK, "life = after *")),
    _naic("interest_with_opinion", "Interest rate risk with an unqualified actuarial opinion", "R4",
          Place(_RBC, _BUSINESS_RISK, "annuities = after * sum("),
          Place(_RBC, _BUSINESS_RISK, "life = after *")),
    _naic("business_life", "Business risk: life and annuity premium", "R4", Place(_RBC, _BUSINESS_RISK, 'factors.factor("business_life")')),
    _naic("business_health", "Business risk: health premium", "R4", Place(_RBC, _BUSINESS_RISK, 'factors.factor("business_health")')),
    _naic("operational", "Operational risk, as a share of the rest", "R5", Place(_RBC, "control_level", 'factors.factor("operational")')),
    in_code("Rating scale", "The NAIC designation of each credit rating", "RATING_SCALE", _SCALE, "R1",
            Place(_RBC_ASSETS, "_classified", "naic_designation(rating)")),
    *_assets((_CLASSIFIED,), Place(_RBC_ASSETS, "issuer_names", 'name = assets["issuer"]'), "R1",
             asset("Assets.naic_designation", "NAIC designation, when the rating does not give it", "naic_designation", "R1", _CLASSIFIED),
             Entry("Assets.repaid_from", "Month from which the asset can be repaid early",
                   "Asset file: `first_call_months` of a bond, `lockout_months` and `yield_maintenance_months` of a loan",
                   (Place(_RBC_ASSETS, "_callable_excess", "return share * np.where(months[None, :] >= repaid"),), "R1",
                   Place(_RBC_ASSETS, "repayment_prices", "first = np.maximum("))),
    from_run("Book values", "Book value of each asset at every year-end ($)", _BY_ASSET, _BOOK, "R1",
             Place(_RBC_ASSETS, "asset_risk", "book = balances_at(")),
    from_run("Repayment amounts", "What each asset could be repaid at, at every year-end ($)", "its par outstanding x its call price",
             Place(_RBC_ASSETS, "_callable_excess", "par = balances_at("), "R1",
             Place(_RBC_ASSETS, "_callable_excess", "above = np.maximum(")),
    _charged("amount_at_risk", "Net amount at risk ($)", "face amount in force - reserve",
             Place(_RBC_ITEMS, "_rbc_columns", "columns[RbcItem.AMOUNT_AT_RISK] ="), "R2, R3", Place(_RBC, _INSURANCE, "flexible, fixed = ")),
    _charged("longevity_reserve", "Payout annuity reserve ($)", "the pension reserve", Place(_RBC, _EXPOSED, '"longevity_reserve": low *'), "R3",
             Place(_RBC, _INSURANCE, 'reserve = x["longevity_reserve"]')),
    _charged("annuity_low_risk", "Annuity reserve with low interest rate risk ($)",
             "reserves of contracts with a market value adjustment, and of pensions",
             Place(_RBC_ITEMS, "_rbc_columns", "columns = {RbcItem.LOW_RISK: np.where(adjusted"), "R2, R4",
             Place(_RBC, _BUSINESS_RISK, "annuities = after * sum(")),
    _charged("annuity_medium_risk", "Annuity reserve with medium interest rate risk ($)",
             "reserves of contracts with a surrender charge of 5% or more",
             Place(_RBC_ITEMS, "_rbc_columns", "RbcItem.MEDIUM_RISK: np.where("), "R2, R4", Place(_RBC, _BUSINESS_RISK, "annuities = after * sum(")),
    _charged("annuity_high_risk", "Annuity reserve with high interest rate risk ($)", "reserves of the other contracts",
             Place(_RBC_ITEMS, "_rbc_columns", "RbcItem.HIGH_RISK: np.where("), "R2, R4",
             Place(_RBC, _BUSINESS_RISK, "annuities = after * sum(")),
    _charged("life_low_risk", "Life insurance reserve ($)", "the whole life reserve", Place(_RBC, _EXPOSED, '"life_low_risk": low *'), "R4",
             Place(_RBC, _BUSINESS_RISK, "life = after *")),
    _charged("life_premium", "Life and annuity premium of the year ($)",
             "premiums of the 12 months before. At the first year-end the block's `prior_year_premium` in company.json, or else an estimate",
             Place(_RBC, _EXPOSED, "premium = _year_before("), "R4", Place(_RBC, _BUSINESS_RISK, 'business = after * (x["life_premium"]')),
    _charged("health_premium", "Health premium of the year ($)", "health premiums of the 12 months before. At the first year-end as for life premium",
             Place(_RBC, _EXPOSED, "premium = _year_before("), "R4",
             Place(_RBC, _BUSINESS_RISK, '+ x["health_premium"]')),
    _charged("ltc_premium", "Long-term care premium of the year ($)",
             "long-term care premiums of the 12 months before. At the first year-end as for life premium",
             Place(_RBC, _EXPOSED, 'out["ltc_premium"] ='),
             "R3", Place(_RBC, _HEALTH, "premium, claims = ")),
    _charged("ltc_claims", "Long-term care claims incurred in the year ($)",
             "benefits paid + increase in the claim reserve. At the first year-end the block's `prior_year_claims`, or else an estimate",
             Place(_RBC, _EXPOSED, 'out["ltc_claims"] ='), "R3", Place(_RBC, _HEALTH, "premium, claims = ")),
    _charged("ltc_claim_reserve", "Long-term care claim reserve ($)", "the reserve on claims", Place(_RBC, _EXPOSED, 'out["ltc_claim_reserve"] ='),
             "R3", Place(_RBC, _HEALTH, 'x["ltc_claim_reserve"]')),
    _charged("disease_premium", "Specified disease premium of the year ($)", "premiums of the 12 months before",
             Place(_RBC, _EXPOSED, 'out["disease_premium"] ='), "R3",
             Place(_RBC, _HEALTH, 'disease = x["disease_premium"]')),
    _charged("disease_claim_reserve", "Specified disease claim reserve ($)", "the reserve on claims",
             Place(_RBC, _EXPOSED, 'out["disease_claim_reserve"] ='), "R3",
             Place(_RBC, _HEALTH, 'x["disease_claim_reserve"]')),
    _charged("surplus_before_limits", "Surplus before limits ($)",
             "assets at book value - reserve - IMR - tax owed. The statements workbook works it out",
             Place(_RBC, "rbc_result", "surplus_before_limits="), "R6",
             Place(_RBC, _TESTS, "counted = admission.apply(")),
    _charged("imr_balance", "Interest maintenance reserve ($)", "gains and losses on sales, less what has been released", _IMR, "T9",
             Place(_LIMITS, _COUNTS, "imr = rows[AssetBalance.IMR.value]")),
    _charged("deferred_tax_asset", "Deferred tax asset ($)", "tax rate x what the tax return has yet to take in", _DEFERRED, "T7", _COUNTED_TAX),
    _charged("deferred_tax_reversing_3_years", "Deferred tax that reverses in 3 years ($)", "tax rate x what of it the return takes in by then",
             _REVERSING, "T7", _COUNTED_TAX),
    _charged("deferred_tax_reversing_1_year", "Deferred tax that reverses in 1 year ($)", "tax rate x what of it the return takes in by then",
             _REVERSING, "T7", _COUNTED_TAX),
)

# ---------------------------------------------------------------------------
# Bermuda capital
# ---------------------------------------------------------------------------

_BMA_FACTORS = "inputs/tables/bma/bscr_factors.csv"
_CAPITAL, _RATE_RISK, _MODULES, _LONG_TERM = "_with_capital", "_interest", "charges_by_module", "_long_term_risk"
_BMA_CLASS, _BMA_CHARGE = Place(_BSCR_ASSETS, "bscr_assets", "classes = [_bscr_class("), Place(_BSCR_ASSETS, "bscr_assets", "factor = np.array(")
_AT_DATE, _AHEAD = "_BlockRun.exposures_at", "insurance_charges"


def _bma(group: str, what: str, step: str, *places: Place) -> Entry:
    """A group of the Authority's factors, those of the year-end `bscr.year` names, or else the valuation's."""
    return Entry(f"Factors.{group}", what, f"`{_BMA_FACTORS}`: group `{group}`", places, step)


def _correlations(key: str, what: str, groups: str, *places: Place) -> Entry:
    return Entry(key, f"Correlations {what}", f"`{_BMA_FACTORS}`: {groups}", places, "B6")


def _balance(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """A block's figure at a year-end, from its run."""
    return from_run(f"Balances.{column}", what, how, set_at, step, *places)


def _ahead(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """What a block is charged on in each year ahead of a year-end."""
    return from_run(f"Years ahead.{column}", what, how, set_at, f"{step}, B7", *places,
                    Place(_BSCR, "risk_margin", "charges = insurance_charges(by_year"))


def _bermuda_rule(key: str, what: str, name: str, step: str, *places: Place) -> Entry:
    return setting(key, what, f"bscr.{name}", step, *places)


_LAPSE_CHARGE = Place(_BSCR, _AHEAD, '"lapse": np.maximum.reduce(')

BERMUDA_CAPITAL: Tuple[Entry, ...] = (
    _SCENARIO, _YEAR_END, *_sizes(Place(_BSCR, "scale_bscr", "exposures[amounts], by_year[ahead] = exposures[amounts] * size")),
    _bermuda_rule("Company_issuers", "Number of issuers, all of one size (0: the names on the sheet Assets)", "issuers", "B6",
                  Place(_BSCR, "_concentration", 'return x["named_charge"]')),
    _bermuda_rule("Cash_rating", "Credit rating of the bank that holds the cash", "cash_rating", "B1",
                  Place(_BSCR_ASSETS, "_bscr_class", 'return "cash", bscr_rating(cash_rating)')),
    _bermuda_rule("Operational_risk", "Operational risk, as a share of the rest", "operational_risk", "B6, B7",
                  Place(_BSCR, "requirement_before_relief", "operational = rules.operational_risk"),
                  Place(_BSCR, "risk_margin", "after = (1.0 + rules.operational_risk)")),
    in_code("Old_operational_cap", "Operational risk: the most that the old formula takes", "OLD_OPERATIONAL_CAP",
            Place(_BSCR, "", "OLD_OPERATIONAL_CAP"), "B6",
            Place(_BSCR, "_old_operational", "return min(rules.operational_risk, OLD_OPERATIONAL_CAP)")),
    _bermuda_rule("Alm_credit", "Credit for asset and liability management in the old interest rate charge", "alm_credit", "B3",
                  Place(_BSCR, _RATE_RISK, "(1.0 - rules.alm_credit)")),
    _bermuda_rule("Premiums_adjustable", "Premiums or charges can be changed enough to matter (yes or no)", "adjustable_premiums", "B4",
                  Place(_BSCR_LIABILITY, "insurance_by_year", "risk[name] * adjustable")),
    _bermuda_rule("Fully_phased_in", "The new formula alone, at every date (yes or no)", "fully_phased_in", "B6",
                  Place(_BSCR, "BscrRules.weights", "return FULLY_PHASED_IN if self.fully_phased_in")),
    setting("Tax_rate", "Tax rate for deferred tax and tax relief", "bscr.tax_rate`, or else `income_tax.rate", "B8",
            Place(_BSCR, "_tax_position", '"tax_rate": paid if rules.tax_rate is None'),
            Place(_BSCR, _CAPITAL, 'rate = x["tax_rate"]')),
    _bermuda_rule("Asset_supported", "Future profits support a net deferred tax asset (yes or no)", "deferred_tax_asset_supported", "B8",
                  Place(_BSCR, _CAPITAL, 'out["deferred_tax"] = deferred if')),
    _bermuda_rule("Minimum_margin", "Minimum margin of solvency ($)", "minimum_margin", "B8",
                  Place(_BSCR, _CAPITAL, 'floor = factors.band("minimum_margin"')),
    _bma("bond", "Bonds, by BSCR rating", "B1", _BMA_CHARGE), _bma("rmbs", "Residential mortgage-backed securities, by BSCR rating", "B1",
                                                                   _BMA_CHARGE),
    _bma("cmbs_abs", "Commercial mortgage-backed and other asset-backed securities, by BSCR rating", "B1", _BMA_CHARGE),
    _bma("mortgage", "Mortgage loans", "B1", _BMA_CHARGE),
    _bma("cash", "Cash, by the rating of the bank", "B1", _BMA_CHARGE),
    _bma("interest_duration_shock", "Interest rate shock of the old formula", "B3",
         Place(_BSCR, _RATE_RISK, 'old = factors.factor("interest_duration_shock")')),
    _bma("amount_at_risk", "Net amount at risk, by its size", "B4", Place(_BSCR, _AHEAD, "return adjustable * factors.average(name, size")),
    _bma("illness_at_risk", "Critical illness at risk, by its size", "B4", Place(_BSCR, _AHEAD, "return adjustable * factors.average(name, size")),
    _bma("correlation_basic", "Correlation of market with insurance risk", "B6",
         Place(_BSCR, "requirement_before_relief", 'factors.correlation("correlation_basic"')),
    _bma("correlation_old", "Correlation of mortality with longevity in the old formula", "B6",
         Place(_BSCR, "_old_insurance_square", 'factors.correlation("correlation_old"')),
    _bma("sba_offset", "What margins in the best estimate take off the interest rate charge", "B3",
         Place(_BSCR, _RATE_RISK, 'offset = np.minimum(factors.factor("sba_offset", "share")')),
    _bma("deferred_tax_limit", "Most tax relief, as a share of the charge", "B8", Place(_BSCR, _CAPITAL, 'factors.factor("deferred_tax_limit")')),
    _bma("cost_of_capital", "Cost of capital in the risk margin, a year", "B7",
         Place(_BSCR, "risk_margin", 'margin = factors.factor("cost_of_capital")')),
    _bma("target_capital_level", "Target capital level, as a multiple of the requirement", "B8",
         Place(_BSCR, _CAPITAL, 'factors.factor("target_capital_level")')),
    _bma("minimum_margin", "Minimum margin of solvency, by the size of the assets", "B8",
         Place(_BSCR, _CAPITAL, 'floor = factors.band("minimum_margin"')),
    in_code("Rating scale", "The BSCR rating of each credit rating", "RATING_SCALE", _SCALE, "B1",
            Place(_BSCR_ASSETS, "_bscr_class", "bscr_rating(rating)"), Place(_RATINGS, "bscr_rating", "return _BSCR.get(")),
    _correlations("Correlation_market", "of market risks when rates down is the worse shock", "group `correlation_market`",
                  Place(_BSCR, _MODULES, '_root(market, factors.correlation("correlation_market", MARKET_RISKS)))')),
    _correlations("Correlation_market_up", "of market risks when rates up is the worse shock",
                  "groups `correlation_market` and `correlation_market_rates_up`",
                  Place(_BSCR, _MODULES, "rates_up, _root(market")),
    _correlations("Correlation_other", "of insurance risks with other insurance risk", "group `correlation_long_term`",
                  Place(_BSCR, _LONG_TERM, 'module(INSURANCE_RISKS, "correlation_long_term")')),
    _correlations("Correlation_stressed", "of insurance risks with lapse and expense risk", "group `correlation_long_term_stressed`",
                  Place(_BSCR, _LONG_TERM, 'module(STRESSED_RISKS, "correlation_long_term_stressed")')),
    Entry("Phase-in", "How far the new formula, and its lapse and expense risks, are phased in each year", f"`{_BMA_FACTORS}`: group `phase_in`",
          (Place(_BSCR, "_capital_requirement", "weights = [rules.weights("), Place(_BSCR, "risk_margin", "weights = {y: rules.weights(")), "B6, B7"),
    *_assets((_BMA_CLASS,), Place(_BSCR_ASSETS, "counterparty_names", 'name = assets["issuer"]'), "B1"),
    from_run("Market values", "Market value of each asset at every year-end ($)", _BY_ASSET, _MARKET, "B1",
             Place(_BSCR_ASSETS, "bscr_assets", "value = balances_at(")),
    _balance("best_estimate", "Best estimate ($)",
             "later cash flows, discounted at the risk-free rates + the spread that gives the scenario-based best estimate",
             Place(_BSCR, _AT_DATE, "row.update({spread: float("), "B2, B3, B8",
             Place(_BSCR, _RATE_RISK, 'gap = np.maximum(x["best_estimate"]'), Place(_BSCR, _CAPITAL, 'out["capital"] = ')),
    _balance("base_requirement", "What the base scenario alone needs ($)",
             "later cash flows, discounted at the risk-free rates + the spread that gives the base scenario's requirement",
             Place(_BSCR, _AT_DATE, "row.update({spread: float("), "B2, B3",
             Place(_BSCR, _RATE_RISK, 'gap = np.maximum(x["best_estimate"]')),
    *(_balance(f"{side}_{way}", f"Rates {way}: fall in the {of} ($)",
               f"value now - value on the Authority's curve for rates {way}, `inputs/tables/bma/interest_rate_shocks.csv`",
               Place(_BSCR, _AT_DATE, text), "B3", Place(_BSCR, _RATE_RISK, "up, down = (x["))
      for way in ("up", "down") for side, of, text in (("asset_loss", "assets", "loss[way] = "),
                                                       ("liability_fall", "best estimate", "fall[way] = "))),
    *(_balance(f"{side}_dollar_duration", f"Dollar duration of the {of}",
               "what they gain when rates fall by 0.25% and lose when they rise by it, for a change of 1",
               Place(_BSCR, _AT_DATE, '_dollar_duration"] = '), "B3",
               Place(_BSCR, _RATE_RISK, "mismatch = np.abs("))
      for side, of in (("asset", "assets"), ("liability", "best estimate"))),
    _balance("current_tax_payable", "Tax owed ($)", "the last month's tax, paid the month after",
             Place(_TAX, "with_income_tax", 'out["current_tax_payable"] = '), "B8", Place(_BSCR, _CAPITAL, 'out["current_tax_payable"] = ')),
    _balance("statutory_reserve", "Statutory reserve ($)", "the block's reserve, net of deferred premiums",
             Place(_ALM, "liability_series", "out[ReserveItem.TOTAL.value] = out["), "B8",
             Place(_BSCR, "_tax_position", 'difference = (statutory + exposure["best_estimate"]')),
    _balance("book_value", "Book value of the assets ($)", "the assets, added up", Place(_ALM, "_alm_rows", "book = totals["), "B8",
             Place(_BSCR, "_tax_position", '- (float(row["asset_market_value"])')),
    _balance("statutory_difference", "Statutory balance sheet's net liabilities over the tax return's ($)", "deferred tax asset / tax rate",
             _DEFERRED, "T7, B8", Place(_BSCR, "_tax_position", "statutory = ")),
    _ahead("amount_at_risk", "Net amount at risk ($)", "face amount in force - best estimate, policy by policy",
           Place(_BSCR_LIABILITY, "insurance_by_year", 'risk["amount_at_risk" if kind'), "B4",
           Place(_BSCR, _AHEAD, "adjustable, fixed = ")),
    _ahead("illness_at_risk", "Critical illness at risk ($)", "lump sums in force - best estimate, policy by policy",
           Place(_BSCR_LIABILITY, "insurance_by_year", 'risk["amount_at_risk" if kind'), "B4",
           Place(_BSCR, _AHEAD, "adjustable, fixed = ")),
    _ahead("morbidity", "Morbidity charge on long-term care ($)", "a share of the claim reserve and of the coming year's premium",
           Place(_BSCR_LIABILITY, "_long_term_care", "charge = factors.factor("), "B4",
           Place(_BSCR, _AHEAD, '"morbidity": x["morbidity"]')),
    _ahead("longevity", "Longevity charge ($)", "best estimate of each pension x the factor for the age",
           Place(_BSCR_LIABILITY, "_longevity", "return (np.maximum(values, 0.0) * for_life"), "B4",
           Place(_BSCR, _AHEAD, '"longevity": x["longevity"]')),
    _ahead("other", "Other insurance risk charge ($)", "a share of the best estimate, by kind of business",
           Place(_BSCR_LIABILITY, "insurance_by_year", 'other = factors.factor("other_insurance"'), "B4",
           Place(_BSCR, _AHEAD, '"other": x["other"]')),
    _ahead("lapse_up", "Loss with lapses up ($)", "policies' best estimates with lapses up - without, where higher",
           Place(_BSCR_LIABILITY, "lapse_losses", 'return {"lapse_up"'), "B5", _LAPSE_CHARGE),
    _ahead("lapse_down", "Loss with lapses down ($)", "policies' best estimates with lapses down - without, where higher",
           Place(_BSCR_LIABILITY, "lapse_losses", 'return {"lapse_up"'),
           "B5", _LAPSE_CHARGE),
    _ahead("mass_lapse", "Loss in a mass lapse ($)", "policies' best estimates in a mass lapse - without, where higher",
           Place(_BSCR_LIABILITY, "lapse_losses", '"mass_lapse": '), "B5",
           Place(_BSCR, _AHEAD, "mass = 0.5 * (")),
    _ahead("mass_lapse_netted", "Loss in a mass lapse, with gains netted ($)", "policies' best estimates in a mass lapse - without, added up",
           Place(_BSCR_LIABILITY, "lapse_losses", '"mass_lapse": '), "B5",
           Place(_BSCR, _AHEAD, "mass = 0.5 * (")),
    _ahead("expense", "Loss with expenses up ($)", "later expenses, higher and growing faster, less what they are",
           Place(_BSCR_LIABILITY, "_expense_stress", "out.append(np.sum(worth[start:]"), "B5",
           Place(_BSCR, _AHEAD, '"expense": np.maximum(')),
    setting("Curves", "Risk-free interest rates of each scenario at every year-end, by term", "scenarios", "B7",
            Place(_BSCR, "_BlockRun.years_from", "free = self.paths[name].spot(")),
)

# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------

_BY_YEAR = "run_by_year"
_AS_LINE, _ASSETS_AS_LINE = Place(_STATEMENTS, _BY_YEAR,
                                  "out[column] = year_totals(liability.get("), Place(_STATEMENTS, _BY_YEAR, "out[column] = year_totals(flows[column]")
_OUTGO, _INVESTED = Place(_ALM, "liability_series", 'out["operating_cash_flow"] -= monthly[col]'), Place(_ALM, "_alm_rows", "nii = (during(")
_YEAR_END_TAX = "TaxReturn._year_end"


def _month(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """What a block's run gives for a month."""
    return from_run(f"Months.{column}", what, how, set_at, step, *places)


def _benefit(column: str, what: str, how: str, set_at: Place) -> Entry:
    return _month(column, what, how, set_at, "S2, F1", _OUTGO, _AS_LINE)


def _reserve(column: str, what: str, how: str) -> Entry:
    return _month(column, what, how, Place(_ALM, "liability_series", "out[item.value] = monthly[item.value]"), "S2, F1",
                  Place(_STATEMENTS, _BY_YEAR, "out[column] = liability.get(column, nothing).to_numpy(dtype=float)[months]"))


def _year_end(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    return from_run(f"Year-ends.{column}", what, how, set_at, step, *places)


_INCOME_TAX_RATE = setting("Tax_rate", "Corporate income tax rate", "income_tax.rate", "T5, T7",
                           Place(_RETURN, "TaxReturn.month", "charged = self.rules.rate"), _DEFERRED)

_TAX_CHOICES = (
    _SCENARIO, _BUSINESS, _YEAR_END,
    Entry("Valuation_date", "Valuation date, from which the tax years count", "Policy files: column `valuation_date`, the same in every block",
          (Place(_TAX, "first_projected_month", "middle = pd.Timestamp("),), "T3"),
    _INCOME_TAX_RATE,
    setting("Stand_alone", "Each block files a tax return on its own (yes or no)", "income_tax.stand_alone", "T5",
            Place(_RETURN, _YEAR_END_TAX, "if rules.stand_alone:")),
    setting("Losses_at_once", "The company has other gains to use capital losses against (yes or no)", "income_tax.capital_losses_at_once", "T5",
            Place(_RETURN, _YEAR_END_TAX, "if not rules.capital_losses_at_once:")),
    in_code("Loss_share", "Most of a year's income that operating losses can offset", "OPERATING_LOSS_SHARE",
            Place(_RETURN, "", "OPERATING_LOSS_SHARE ="), "T5", Place(_RETURN, _YEAR_END_TAX, "loss_used = min(")),
    in_code("Spread", "Months an acquisition expense is deducted over", "ACQUISITION_MONTHS", Place(_TAX_ITEMS, "", "ACQUISITION_MONTHS"), "T2",
            Place(_TAX, "_acquisition_expense", "months = np.where(years >= 2018")),
    in_code("Spread_before", "Months an acquisition expense of an earlier tax year is deducted over", "ACQUISITION_MONTHS_BEFORE_2018",
            Place(_TAX_ITEMS, "", "ACQUISITION_MONTHS_BEFORE_2018"), "T2", Place(_TAX, "_acquisition_expense", "months = np.where(years >= 2018")),
    in_code("Spread_from", "First tax year of the longer deduction period", "2018",
            Place(_TAX, "_acquisition_expense", "months = np.where(years >= 2018"), "T2",
            Place(_TAX, "_acquisition_expense", "months = np.where(years >= 2018")),
    in_code("Own_months", "Months of the deduction that fall in the year itself, from July", "6",
            Place(_TAX, "_AcquisitionExpense.deducted", "self.capitalized * 6.0"), "T2",
            Place(_TAX, "_AcquisitionExpense.deducted", "self.capitalized * 6.0")),
)
_MONTHS = (
    _month("premium", "Premiums ($)", "the liability projection", Place(_CASH_FLOWS, "_project_premium_and_expenses", "premium = active * _col("),
           "S2, F1",
           Place(_ALM, "liability_series", 'out["operating_cash_flow"] = monthly['), _AS_LINE),
    _benefit("benefit", "Claims ($)", "benefits on long-term care and critical illness claims",
             Place("projection/engine/claims.py", "_project_claim_cashflows", "benefit = np.zeros((P, N))")),
    _benefit("death_benefit", "Death benefits ($)", "deaths in the month before x the death benefit",
             Place(_VALUES, "_exit_benefits", "death[:, 1:] = ")),
    _benefit("surrender_benefit", "Surrender benefits ($)", "lapses in the month before x the cash value",
             Place(_VALUES, "_exit_benefits", "surrender[:, 1:] = ")),
    _benefit("maturity_benefit", "Maturity benefits ($)", "policies that mature x what they are paid",
             Place(_VALUES, "_exit_benefits", "maturity = _new_maturities(")),
    _benefit("partial_withdrawal", "Partial withdrawals ($)", "policies in force x what each takes out",
             Place(_VALUES, "_exit_benefits", "partial_withdrawal=A * values.withdrawal")),
    _benefit("annuity_payment", "Annuity payments ($)", "pensions paid to members, survivors and beneficiaries",
             Place(_PAYMENTS, "_annuity_payments", "return (pension * (")),
    _benefit("lump_sum", "Lump sums ($)", "lump sums of members who take one", Place(_PAYMENTS, "_lump_sums", "paid = pension[start, rows]")),
    _benefit("commission", "Commissions and premium taxes ($)", "a share of premium",
             Place(_CASH_FLOWS, "_project_premium_and_expenses", "commission = policy_expense.share_of_premium")),
    _benefit("maint_expense", "Maintenance expenses ($)", "policies in force x the expense a policy",
             Place(_CASH_FLOWS, "_project_premium_and_expenses", "maintenance = (active + on_claim)")),
    _benefit("claim_expense", "Claim expenses ($)", "a share of benefits",
             Place(_CASH_FLOWS, "_project_premium_and_expenses", "claim_expense = policy_expense.share_of_claims")),
    _month("acquisition_expense_capitalized", "Acquisition expense capitalized for tax ($)", "a share of premium, by class of contract",
           Place(_TAX_ITEMS, "_acquisition_capitalized", "return _acquisition_shares("),
           "T2", Place(_TAX, "block_tax", "acquisition = _acquisition_expense(")),
    _month("investment_income", "Investment income ($)", "each asset's book value x its yield, and interest on cash",
           Place(_HOLDINGS, "_holding_flows", 'flows["income"][:, t] ='), "S3, F1", _INVESTED, _ASSETS_AS_LINE),
    _month("investment_expense", "Investment expenses ($)", "each asset's book value x the rate for its class, company.json: `investment_expenses`",
           Place(_HOLDINGS, "_holding_flows", 'flows["expense"][:, t] ='), "S3, F1", _INVESTED, _ASSETS_AS_LINE),
    _month("imr_amortization", "IMR released into income ($)", "gains and losses on sales, in equal parts over the life of what was sold", _IMR,
           "S3, F1", _INVESTED, _ASSETS_AS_LINE),
    _month("default_loss", "Losses on defaults ($)", "book value of what defaults - what is recovered",
           Place(_HOLDINGS, "_holding_flows", 'flows["default_loss"][:, t] ='), "S3, F1",
           Place(_ALM, "_alm_rows", "default_loss = during("), _ASSETS_AS_LINE),
    _month("realized_gain_loss", "Gains and losses on sales ($)", "what is sold x (market value - book value)",
           Place("assets/engine/sales.py", "_sell_holdings", "gain = proceeds - sold_share * sellable_book"), "T8, F1",
           Place(_TAX, "with_income_tax", "deferred_gains = gains["), _ASSETS_AS_LINE),
    _month("realized_loss_in_income", "Losses on sales that go straight to income (negative) ($)",
           "losses on sales from the date in company.json, `imr_limits.liquidity_losses_to_income_from`",
           Place("assets/statutory.py", "ImrEntry.loss_in_income", "return np.minimum(gain, 0.0)"), "T9, F1",
           Place(_ALM, "_alm_rows", "out[AssetFlow.REALIZED_LOSS_IN_INCOME.value] = "), _ASSETS_AS_LINE),
    _month("taxable_investment_income", "Taxable investment income, less expenses ($)", "interest that is taxed - investment expenses",
           Place(_ASSET_TAX, "_assess_tax", 'interest = (float((h["income"]'), "T4",
           Place(_ASSET_TAX, "_assess_tax", "ordinary = float(tax.feed.other_income[t])")),
    _month("ordinary_default_loss", "Losses on defaults that are ordinary ($)", "those on loans and on securities of a trust",
           Place(_ASSET_TAX, "_assess_tax", "ordinary_loss = float("), "T4",
           Place(_ASSET_TAX, "_assess_tax", "ordinary = float(tax.feed.other_income[t])")),
    _month("capital_gains", "Net capital gain ($)", "gains and losses on sales - capital losses on defaults",
           Place(_ASSET_TAX, "_assess_tax", "capital = gains - capital_loss"), "T4, T5",
           Place(_RETURN, "TaxReturn.month", "self._capital += float(capital)")),
    _reserve("active_life_reserve", "Policy reserves ($)", "the reserve workbooks work them out"),
    _reserve("deficiency_reserve", "Deficiency reserves ($)", "the whole life reserve workbook works them out"),
    _reserve("disabled_life_reserve", "Claim reserves and benefits due ($)", "the long-term care reserve workbook works out those on claims"),
    _reserve("deferred_premium_asset", "Deferred premiums ($)", "the whole life reserve workbook works them out"),
    _month("tax_reserve", "Tax reserve ($)", "the greater of the surrender value and a share of the reserve, contract by contract",
           Place(_TAX_ITEMS, "_contract_tax_reserve", "return np.minimum(np.maximum(surrender_value"), "T1, T3",
           Place(_TAX, "block_tax", "tax_reserve = series[")),
    _month("basis_difference", "Book value of assets over their tax basis ($)", "asset file, `book_value` - `tax_basis`, for what is still held",
           Place(_ASSET_TAX, "_start_tax_account", "difference=np.where(np.isnan(basis)"), "T4, T7",
           Place(_TAX, "_deferred_tax", "basis = lines[")),
    Entry("Months.opening_book", "Assets at book value, at the start ($)",
          "Asset file: column `book_value`, times what the block's `cover` scales the assets to",
          (Place(_ALM, "_alm_rows", "book = totals["),), "S1, S3",
          Place(_ALM, "size_assets_to_reserve", "out[col] = out[col] * factor")),
    block_setting("Months.opening_imr", "Interest maintenance reserve, at the start ($)", "opening_imr", "A10, S3",
                  Place("assets/engine/sales.py", "_imr_balances", "opening[0, 0] = opening_imr"), Place(_ALM, "_alm_rows", "imr = totals[")),
    Entry("Past acquisition expense", "Acquisition expense capitalized in each year before the projection ($)",
          "company.json, the block's `opening_acquisition_expense`. Without it: an estimate from the premiums the policies have paid",
          (Place(_TAX, "_acquisition_expense", "vintages = ["),), "T2",
          Place(_TAX, "opening_acquisition_expense", 'estimate = run_details(liability).get("acquisition_expense_by_year")')),
)
_ASSET_CLASSES = "Assets of one class at a year-end ($)"
_LATER = Place(_TAX, "block_tax", "difference=series[ReserveItem.TOTAL.value]")
_CONTROL_LEVEL = Place(_RBC, "control_level", 'return {"rbc_after_covariance": after')

US_STATEMENTS: Tuple[Entry, ...] = (
    *_TAX_CHOICES, *_WHAT_COUNTS, *_MONTHS,
    _year_end("later_3", "Statutory less tax reserve 3 years later ($)", "the liability projection, to its end", _LATER, "T7",
              Place(_TAX, "_reversing", "later = difference[")),
    _year_end("later_1", "Statutory less tax reserve 1 year later ($)", "the liability projection, to its end", _LATER, "T7",
              Place(_TAX, "_reversing", "later = difference[")),
    _year_end("control_level", "Authorized control level ($)", "the US capital workbook works it out", _CONTROL_LEVEL, "R5, R7",
              Place(_RBC, "BlockRbc.ratio_by_month", "ratio = _share(")),
    _year_end("*", _ASSET_CLASSES, f"{_BY_ASSET}, at book value", _BOOK, "F1", Place(_STATEMENTS, _BY_YEAR, "held = assets.frame[")),
)
BERMUDA_STATEMENTS: Tuple[Entry, ...] = (
    *_TAX_CHOICES, *_MONTHS,
    _year_end("other_assets_at_book", "Assets other than cash, at book value ($)", _BY_ASSET, _BOOK, "F1",
              Place(_STATEMENTS, _BY_YEAR, 'out[f"all_{column}"] = ')),
    _year_end("best_estimate", "Best estimate ($)", "the scenario-based best estimate at the date",
              Place(_BSCR, _AT_DATE, "row.update({spread: float("), "B2, F3",
              Place(_STATEMENTS, "_bermuda", 'out["best_estimate"], out["risk_margin"] = ')),
    _year_end("risk_margin", "Risk margin ($)", "the Bermuda capital workbook works it out",
              Place(_BSCR, "risk_margin", 'margin = factors.factor("cost_of_capital")'), "B7, F3",
              Place(_STATEMENTS, "_bermuda", 'out["best_estimate"], out["risk_margin"] = ')),
    _year_end("deferred_tax", "Deferred tax on the economic balance sheet ($)", "the Bermuda capital workbook works it out",
              Place(_BSCR, _CAPITAL, 'out["deferred_tax"] = '), "B8, F3",
              Place(_STATEMENTS, "_bermuda", 'out["deferred_tax_liability"] = ')),
    _year_end("requirement", "Enhanced capital requirement ($)", "the Bermuda capital workbook works it out",
              Place(_BSCR, _CAPITAL, 'out["enhanced_capital_requirement"] = '), "B8, F3",
              Place(_STATEMENTS, "_bermuda", "out[copied] = capital[copied]")),
    _year_end("*", _ASSET_CLASSES, f"{_BY_ASSET}, at market value", _MARKET, "F1", Place(_STATEMENTS, _BY_YEAR, "held = assets.frame[")),
)

# ---------------------------------------------------------------------------
# Dividends
# ---------------------------------------------------------------------------

_STATE, _ACCOUNT = "_state", "_account"
_NET_INCOME, _SURPLUS = Place(_PAYABLE, _ACCOUNT, 'income = rows["net_income"]'), Place(_ALM, "_alm_rows", 'out["surplus"] = book - imr - reserve')
_COUNTED = Place(_PAYABLE, "_counted_capital", 'return (of_blocks("surplus_before_limits")')
_WORKED_OUT = "{} statements workbook works it out"


def _payable_rule(key: str, what: str, name: str, step: str, *places: Place) -> Entry:
    return setting(key, what, f"dividends.{name}", step, *places)


def _yearly(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """What the last run gives of a block: a year's flow, or a balance at a year-end."""
    return from_run(f"Projection.{column}", what, f"the last run, with the dividends paid. {how}", set_at, step, *places)


def _whole(column: str, what: str, how: str, set_at: Place, step: str, *places: Place) -> Entry:
    """The same of the company as a whole."""
    return from_run(f"Company.{column}", what, f"the last run, for the company as a whole. {how}", set_at, step, *places)


def _target_choices(us: bool) -> Tuple[Entry, ...]:
    """The choices on the sheets `Summary` and `Choices`."""
    if us:
        name, read = "rbc.target_ratio", Place(_RBC, _TESTS, 'out["required_capital"] = rules.target_ratio')
        level = "authorized control level"
    else:
        name, read = "dividends.bermuda_target`, or else the Authority's `target_capital_level", Place(_PAYABLE, _STATE,
                                                                                                       "multiple = result.factors.factor(")
        level = "enhanced capital requirement"
    target = setting("Target", f"Capital to hold, as a multiple of the {level}", name, "D2", read,
                     Place(_PAYABLE, _STATE, "required = share * target(company)"))
    adds = _payable_rule("Owner_adds", "The owner puts in what is missing in a year short of capital (yes or no)", "owner_adds_capital", "D3",
                         Place(_PAYABLE, "_more_to_pay", "if not rules.owner_adds_capital:"))
    return (
        _SCENARIO, _BUSINESS, target,
        setting("Last_year_end", "Last year-end counted: the surplus held then is released", "years", "D5",
                Place(_PAYABLE, _ACCOUNT, "released[-1] = surplus[-1]")),
        *(_payable_rule(f"Rate_{k}", f"Discount rate {k}", "discount_rates", "D5",
                        Place(_PAYABLE, "distributable_values", "factor = (1.0 + rate) ** -times")) for k in (1, 2, 3, 4, 5)),
        adds,
        setting("Tax_rate", "Corporate income tax rate, on what surplus earns", "income_tax.rate", "D4",
                Place(_PAYABLE, "_after_tax_growth", "1.0 - (tax.rate if tax is not None")),
        in_code("Ordinary_share", "Dividend that needs no approval, as a share of surplus", "ORDINARY_SHARE", Place(_PAYABLE, "", "ORDINARY_SHARE"),
                "D6", Place(_PAYABLE, "_with_ordinary_limit", "limit = ORDINARY_SHARE[basis]")),
        *_WHAT_COUNTS,
        Entry("Run_target", "Capital the run held, as a multiple of the requirement", target.set_in, target.places, target.step),
        Entry("Run_owner_adds", "The owner put in what was missing in the run (yes or no)", adds.set_in, adds.places, adds.step),
        _payable_rule("Run_tolerance", "How close to the target the run brought capital, as a share of the opening reserve", "tolerance", "D3",
                      Place(_PAYABLE, "_Scenario.settle", "allowed = rules.tolerance *")),
    )


def _run_figures(us: bool) -> Tuple[Entry, ...]:
    """The sheets `Projection`, `Company` and `Monthly`."""
    regime = "The US" if us else "The Bermuda"
    statement = _WORKED_OUT.format(regime)
    income = {
        "premium": ("Premiums ($)", _AS_LINE), "investment_income": ("Investment income ($)", _ASSETS_AS_LINE),
        "investment_expense": ("Investment expenses ($)", _ASSETS_AS_LINE),
        "imr_amortization": ("IMR released into income ($)", _ASSETS_AS_LINE), "benefits": ("Benefits ($)", _AS_LINE),
        "commission": ("Commissions and premium taxes ($)", _AS_LINE),
        "expenses": ("Maintenance and claim expenses ($)", _AS_LINE), "income_tax": ("Federal income tax ($)",
                                                                                     Place(_TAX, "with_income_tax", 'out["net_income"] = ')),
        "default_loss": ("Losses on defaults ($)", _ASSETS_AS_LINE), "sale_losses": ("Losses on sales not held in the IMR ($)", _ASSETS_AS_LINE)}
    balances = {
        "book_value": ("Assets at book value ($)", Place(_ALM, "_alm_rows", "book = totals[")),
        "total_reserve": ("Statutory reserve, net of deferred premiums ($)", Place(_ALM, "liability_series", "out[ReserveItem.TOTAL.value] = out[")),
        "imr_balance": ("Interest maintenance reserve ($)", _IMR)}
    level = (_yearly, _whole)
    if us:
        own = (
            *(give("requirement", "Authorized control level ($)", "The US capital workbook works it out", _CONTROL_LEVEL, "R5, D2, D7",
                   Place(_RBC, _TESTS, 'out["required_capital"] = rules.target_ratio'),
                   Place(_PAYABLE, _STATE, "required = share * target(company)")) for give in level),
            *(give("run_admitted", "Deferred tax that counted in the run ($)", "The US capital workbook works it out",
                   Place(_LIMITS, _COUNTS, 'out["admitted_deferred_tax"] = '), "T7, D7", _COUNTED) for give in level),
            *(give("run_nonadmitted", "Negative IMR that did not count in the run ($)", "The US capital workbook works it out",
                   Place(_LIMITS, _COUNTS, 'out["nonadmitted_imr"] = '), "T9, D7", _COUNTED) for give in level))
    else:
        capital = Place(_BSCR, _CAPITAL, 'out["capital"] = ')
        economic = (("market_value", "Assets at market value ($)", _MARKET),
                    ("best_estimate", "Best estimate ($)", Place(_BSCR, _AT_DATE, "row.update({spread: float(")),
                    ("risk_margin", "Risk margin ($)", Place(_BSCR, "risk_margin", 'margin = factors.factor("cost_of_capital")')),
                    ("economic_tax", "Deferred tax on the economic balance sheet ($)", Place(_BSCR, _CAPITAL, 'out["deferred_tax"] = ')))
        own = (
            *(give("requirement", "Enhanced capital requirement ($)", "The Bermuda capital workbook works it out",
                   Place(_BSCR, _CAPITAL, 'out["enhanced_capital_requirement"] = '), "B8, D2, D7",
                   Place(_PAYABLE, _STATE, 'return multiple * result.frame["enhanced_capital_requirement"]'),
                   Place(_PAYABLE, _STATE, "required = share * target(company)")) for give in level),
            *(give("control_level", "Authorized control level, for the limits on statutory surplus ($)", "The US capital workbook works it out",
                   _CONTROL_LEVEL, "R5, R7",
                   Place(_PAYABLE, "_statutory_surplus", "company = _together(each, statutory_rules)")) for give in level),
            *(_yearly(column, what, "The Bermuda capital workbook works it out" if column != "market_value" else "Its assets, added up", set_at,
                      "B8, D2", capital) for column, what, set_at in economic),
            _whole("economic", "Economic capital in the run ($)", "The Bermuda capital workbook works it out", capital, "B8, D2",
                   Place(_PAYABLE, _STATE, 'capital = capital + share * (company.frame["capital"]')))
    return (
        *(_yearly(column, what, statement, set_at, "F1, D4", _NET_INCOME) for column, (what, set_at) in income.items()),
        *(_yearly(column, what, statement, set_at, "S3, D4", _SURPLUS) for column, (what, set_at) in balances.items()),
        _yearly("current_tax_payable", "Income tax owed ($)", statement, Place(_TAX, "with_income_tax", 'out["current_tax_payable"] = '), "T8, D4",
                Place(_TAX, "with_income_tax", 'out["surplus"] = out["surplus"] - ')),
        _yearly("deferred", "Deferred tax, all of it ($)", _WORKED_OUT.format("The US"), _DEFERRED, "T7, D2", _COUNTED_TAX),
        _yearly("soon_3", "Deferred tax that reverses in 3 years ($)", _WORKED_OUT.format("The US"), _REVERSING, "T7, D2", _COUNTED_TAX),
        _yearly("soon_1", "Deferred tax that reverses in 1 year ($)", _WORKED_OUT.format("The US"), _REVERSING, "T7, D2", _COUNTED_TAX),
        *own,
        from_run("Monthly.net_investment_income", "Net investment income of a block's assets, month by month ($)",
                 "the last run, with the dividends paid", _INVESTED, "S3, D4",
                 Place(_PAYABLE, "_after_tax_growth", 'monthly = 1.0 + np.divide(rows["net_investment_income"]')),
        from_run("Monthly.asset_book_value", "Book value of a block's assets at the start of each month ($)", "the last run, with the dividends paid",
                 Place(_ALM, "_alm_rows", "book = totals["), "S3, D4",
                 Place(_PAYABLE, "_after_tax_growth", 'book = rows["asset_book_value"]')),
    )


US_DIVIDENDS: Tuple[Entry, ...] = (*_target_choices(True), *_run_figures(True))
BERMUDA_DIVIDENDS: Tuple[Entry, ...] = (
    *_target_choices(False),
    _payable_rule("Run_floor", "Statutory surplus that had to be left in the run ($)", "statutory_floor", "D2",
                  Place(_PAYABLE, _STATE, "room.append(over(np.full(")),
    *_run_figures(False),
)

__all__ = ["BERMUDA_CAPITAL", "BERMUDA_DIVIDENDS", "BERMUDA_STATEMENTS", "BOND_VALUES", "US_CAPITAL", "US_DIVIDENDS", "US_STATEMENTS"]
