"""
amw.audit.us_capital
====================
**US life risk-based capital in Excel, for each block and the company: Steps R1-R7, C3 and V1-V4 worked out again.**

Inputs : a company's US results (`amw.runner.company.run_company`): each block's assets and their book values, its reserves,
         net amount at risk, premiums and claims, and its surplus before the limits on what counts; the NAIC's factors.
Calc   : every asset's charge from its designation and book value; insurance, interest rate and business risk; the formula
         with its square root; how much deferred tax and negative IMR counts; the ratio and the level of action. All of it is
         worked out for each block, for the company and for every other set of blocks (`amw.audit.capital`).
Outputs: a workbook that ties to the engine for each block and the company at every year-end of every scenario. Change an asset, a
         factor or the size of a block and the requirement and the savings between blocks follow.

Upstream  : `capital` and `capital_inputs` (the sheets both regimes share), `limits`; `amw.runner.rbc` and `amw.assets.rbc` (the figures
            compared with).
Downstream: `python -m amw.audit <company>`, and an actuary with Excel.
Back-trace: `docs/formula-map.md` Steps R1-R7, C3 and V1-V4; `docs/guide.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union

from amw.assets import AssetBalance
from amw.assets.rbc import issuer_names, repayment_prices
from amw.runner.company import CompanyResult
from amw.runner.income_tax import DEFERRED_TAX, REVERSING_COLUMNS
from amw.runner.rbc import ACTION_LEVELS, INTEREST_SHARE_LIMIT, INTEREST_STRESS, TREND_TEST_BELOW, TREND_TEST_FLOOR

from .capital import CapitalWorkbook, Choices, Line
from .capital_inputs import Assets, Factors, Pick
from .company_sheets import input_table
from .input_map_company import US_CAPITAL
from .limits import deferred_tax_steps, imr_steps, limit_choices
from .step_sheets import Col, Given, Part, StepSheet, Term

_YES_NO = ("yes", "no")
_IMR, (_SOON_3, _SOON_1) = AssetBalance.IMR.value, REVERSING_COLUMNS
#: What a block's liability is charged on, and the items of its balance sheet: the engine's column and its heading.
LIABILITY = (
    ("amount_at_risk", "Net amount at risk"), ("longevity_reserve", "Payout annuity reserve"),
    ("annuity_low_risk", "Annuity reserve, low interest rate risk"), ("annuity_medium_risk", "Annuity reserve, medium risk"),
    ("annuity_high_risk", "Annuity reserve, high risk"), ("life_low_risk", "Life insurance reserve"),
    ("life_premium", "Life and annuity premium of the year"), ("health_premium", "Health premium of the year"),
    ("ltc_premium", "Long-term care premium"), ("ltc_claims", "Long-term care claims incurred"),
    ("ltc_claim_reserve", "Long-term care claim reserve"), ("disease_premium", "Specified disease premium"),
    ("disease_claim_reserve", "Specified disease claim reserve"),
)
BALANCES = (
    ("surplus_before_limits", "Surplus before limits"), (_IMR, "Interest maintenance reserve"), (DEFERRED_TAX, "Deferred tax asset"),
    (_SOON_3, "Deferred tax reversing in 3 years"), (_SOON_1, "Deferred tax reversing in 1 year"),
)
#: The asset charges: the kind of asset on `Asset charges`, and a heading.
CHARGES = (("bond", "Bonds"), ("agency", "Agency securities"), ("clo", "Collateralized loans"), ("mortgage", "Mortgage loans"), ("cash", "Cash"))
#: The last steps of the formula, also used for where the saving comes from.
INSURANCE = "SQRT({mortality_risk}^2+{longevity_risk}^2+2*F_longevity_correlation*{mortality_risk}*{longevity_risk})+{health_risk}"
COVARIANCE = "{business_risk}+SQRT(({asset_risk}+{interest_rate_risk})^2+{insurance_risk}^2)"
OPERATIONAL = "MAX(F_operational*{rbc_after_covariance}-{business_risk},0)"
CONTROL = "0.5*({rbc_after_covariance}+{operational_risk})"
_HOW_TO = [
    "Summary: choose a scenario and a year-end, and change the size of a block. The whole workbook follows.",
    "Diversification: what each block needs alone and adds to the company, what every pair saves, where the saving comes from, and one block at "
    "other sizes.",
    "Assets and Book values: change an asset's class, rating, designation, issuer or book value, or add one in the empty rows. The surplus on "
    "Liabilities is an input too: it does not follow.",
    "Factors and Choices: change a factor of the NAIC, the target, the tax rate or the number of issuers.",
    "Cases has the formula itself. Each row is a set of blocks at a date and each column a step, so following one row is following them all.",
    "The Check sheet compares with the engine for the scenario and year-end chosen. After you change an input it shows what the change does.",
]
_SOURCES = ["NAIC, Life and Fraternal Risk-Based Capital Forecasting and Instructions: the factors by year in "
            "inputs/tables/naic/life_rbc_factors.csv (docs/methods.md has the references).",
            "SSAP No. 101 (deferred tax), SSAP No. 7 and INT 23-01 (the interest maintenance reserve)."]


def write_us_capital(path: Union[str, Path], result: CompanyResult, title: str = "") -> Path:
    """Write the workbook for a company's US results, and give back where it is."""
    return _UsCapital(Path(path), result, title or f"{result.company.name}: US risk-based capital",
                      "Works out risk-based capital from each block's assets, reserves, premiums and claims, for every block by itself and for the "
                      "company, and what the blocks save each other. It is the calculation of amw.runner.rbc (Steps R1-R7 of docs/formula-map.md) "
                      "worked out again in Excel, and the Check sheet shows that the two agree.",
                      _HOW_TO, _SOURCES, US_CAPITAL).write()


class _UsCapital(CapitalWorkbook):
    regime, requirement, held, ratio = "us", "required_capital", "total_adjusted_capital", "rbc_ratio"
    names, name_of = ("by_issuer", "issuer", "ranked"), staticmethod(issuer_names)
    not_added = ("issuers", "unnamed")
    lines = (
        Line("asset_risk", "C-1o: assets"), Line("interest_rate_risk", "C-3a: interest rates"), Line("mortality_risk", "C-2: mortality"),
        Line("longevity_risk", "C-2: longevity"), Line("health_risk", "C-2: long-term care and specified disease"),
        Line("insurance_risk", "C-2: insurance"), Line("business_risk", "C-4a: business"), Line("rbc_after_covariance", "RBC after covariance"),
        Line("operational_risk", "Operational risk"), Line("authorized_control_level", "Authorized control level"),
        Line("required_capital", "Capital needed at the target"), Line("surplus_before_limits", "Surplus before limits", saves=False),
        Line("nonadmitted_imr", "Negative IMR that does not count", saves=False),
        Line("admitted_deferred_tax", "Deferred tax that counts", saves=False),
        Line("total_adjusted_capital", "Total adjusted capital", saves=False), Line("excess_capital", "Capital above the target", saves=False),
        Line("rbc_ratio", "Ratio to authorized control level", "percent", False),
        Line("action_ratio", "Ratio to company action level", "percent", False),
    )

    # -- choices and inputs ---------------------------------------------------------------

    def choices(self) -> List[Choices]:
        rules, admission = self.whole.rules, self.whole.admission
        levels = zip(("Level_mandatory", "Level_authorized", "Level_regulatory", "Level_company"), ACTION_LEVELS)
        return [
            Choices("The formula", "R3, R4, R5", (
                Given("Tax_rate", "Tax rate that comes off the charges", rules.tax_rate, "percent",
                      "Every charge is taken after the tax its loss would save."),
                Given("Target_ratio", "Target: capital as a multiple of the authorized control level", rules.target_ratio, "number",
                      "8 is 400% of company action level."),
                Given("Company_issuers", "Number of bond issuers (0: count them on the Assets sheet)", rules.issuers or 0, "integer",
                      "Few issuers raise the charge on bonds. A block that names none takes the NAIC's highest factor."),
                Given("Premiums_flexible", "Life insurance premiums can be changed within five years", "yes" if rules.pricing_flexibility else "no",
                      "text",
                      "yes takes the lower mortality factors: premiums or charges can be changed enough to matter.", _YES_NO),
                Given("Adequacy_opinion", "The actuarial opinion on asset adequacy is unqualified", "yes" if rules.asset_adequacy_opinion else "no",
                      "text",
                      "yes takes a third off the interest rate risk factors.", _YES_NO),
                Given("Company_at_risk", "The whole company's net amount at risk, if more than these blocks' ($)",
                      rules.company_amount_at_risk or 0.0,
                      "dollars", "Mortality factors fall as it grows."),
                Given("Company_longevity", "The whole company's payout annuity reserves, if more than these blocks' ($)",
                      rules.company_longevity_reserve or 0.0, "dollars", "Longevity factors fall as they grow."))),
            Choices("What counts as capital", "R7, T7, T9", limit_choices(admission.imr_limits, admission.rbc_ratio or 0.0)),
            Choices("The tests", "R6", (
                *(Given(name, f"Level of action: {what}", multiple, "number", "With capital up to this multiple of the authorized control level.")
                  for name, (multiple, what) in levels),
                Given("Trend_below", "The trend test applies below this multiple", TREND_TEST_BELOW, "number",
                      "Capital less another year's fall in the margin is compared with the next line."),
                Given("Trend_floor", "The trend test calls for action under this multiple", TREND_TEST_FLOOR, "number"),
                Given("Interest_share_limit", "Interest rate risk's share of the risks", INTEREST_SHARE_LIMIT, "percent",
                      "Annuities need cash flow testing above it."),
                Given("Interest_stress", "Times the annuities' interest rate risk is added", INTEREST_STRESS, "number",
                      "They also need it with capital under the RBC with that much more of their risk."))),
        ]

    def terms(self) -> List[Term]:
        return [Term("Clo_factors", "The year has factors for collateralized loans (1 = yes)", 'IF(COUNTIF(Factor_group,"clo")>0,1,0)',
                     how="Whether Factors has the group. Without it they are charged as bonds.")]

    def inputs(self) -> None:
        self.factors = Factors(self.book, self.whole.factors, ("bond", "clo", "mortgage", "cash"),
                               "Source: NAIC life RBC instructions; inputs/tables/naic/life_rbc_factors.csv. Before tax.")
        self.factors.in_use([
            Pick("mortality", "Mortality", "Premiums_flexible", "life_flexible|", "life_not_flexible|"),
            *(Pick(f"rates_{risk}", f"Interest rates: reserves of {risk} risk", "Adequacy_opinion", f"interest_with_opinion|{risk}",
                   f"interest|{risk}")
              for risk in ("low", "medium", "high"))])
        self.assets = Assets(self.book, self.runs, self.of, AssetBalance.BOOK_VALUE.value, self.name_of, self.ten_largest_names(),
                             lambda run: repayment_prices(run.asset_inventory, self.months))
        book = self.assets.amounts("Book values", "Book value of each asset at every year-end, before the month's liability cash flow ($).")
        back = self.assets.repayments("Repayment amounts", "What each asset that can be repaid early would be repaid at: its call price, or par ($).")
        rows = {}
        for block, part in self.parts.items():
            x = part.exposures
            rows[block] = x.assign(amount_at_risk=x["amount_at_risk_flexible"] + x["amount_at_risk_not_flexible"])
        self.tables = {"own": input_table(
            self.book, "Liabilities", "What each block's liability is charged on, and its surplus, at every year-end ($).",
            "From the projection: Steps R2, S3, T7 and T8. Premiums and claims are of the 12 months to the date.", self.of,
            (*LIABILITY, *BALANCES), rows)}
        at_date = "INDEX({%s.by_date},1,Scenario_start+{no})"
        self.asset_sheet("Each asset's factor, book value and charge, for the scenario chosen ($).", (
            Part("Its NAIC designation", "R1", (
                Col("scale_row", "Row of its rating on the rating scale", "integer",
                    "On Factors, in S&P's notation or else in Moody's. 0: not there.",
                    "IFERROR(MATCH({asset.rating},Rating_scale,0),IFERROR(MATCH({asset.rating},Rating_moodys,0),0))"),
                Col("designation", "NAIC designation", "text", "Its own on Assets, else the one of its rating.",
                    'IF({asset.naic_designation}<>"",{asset.naic_designation},IF({scale_row}=0,"",INDEX(Rating_naic,{scale_row})&""))'))),
            Part("What kind of asset it is", "R1", (
                Col("exempt", "Government or exempt (1 = yes)", "integer",
                    "Assets says exempt, or gives no designation and the sector is government.",
                    'IF(OR({asset.naic_designation}="exempt",'
                    'AND({asset.naic_designation}="",OR({asset.sector}="government",{asset.sector}="treasury"))),1,0)'),
                Col("agency", "Agency security (1 = yes)", "integer", "Rated AGENCY, with no designation on Assets.",
                    'IF(AND({asset.naic_designation}="",{asset.rating}="AGENCY"),1,0)'),
                Col("bond_kind", "Its kind, if a bond", "text", "exempt, agency, clo, or else bond.",
                    'IF({exempt}=1,"exempt",IF({agency}=1,"agency",IF(AND({asset.asset_class}="clo",Clo_factors=1),"clo","bond")))'),
                Col("kind", "Kind", "text", "cash, mortgage, or its kind of bond, by its class on Assets.",
                    'IF({asset_id}="","",IF({asset.asset_class}="cash","cash",IF({asset.asset_class}="mortgage_loan","mortgage",{bond_kind})))'))),
            Part("Its factor", "R1", (
                Col("group", "Group of its factor", "text", "Its kind. Exempt and agency securities are items of the group bond.",
                    'IF(OR({kind}="exempt",{kind}="agency"),"bond",{kind})'),
                Col("item", "Item of its factor", "text", "The category of a mortgage, nothing for cash, exempt or agency, or else the designation.",
                    'IF({kind}="mortgage",{asset.rating},IF({kind}="cash","",IF({group}={kind},{designation},{kind})))'),
                Col("row", "Row of its factor", "integer", "Of the group and item on Factors.",
                    'IF({kind}="",0,MATCH({group}&"|"&{item},Factor_key,0))'),
                Col("factor", "Factor", "factor", "From Factors.", "IF({row}=0,0,INDEX(Factor_value,{row}))"),
                Col("tax_share", "Share of the tax rate it is relieved of", "percent", "From Factors.",
                    "IF({row}=0,0,INDEX(Factor_tax_share,{row}))"))),
            Part("Whether its name can be one of the ten largest, and is charged again", "R1", (
                Col("name", "Name it counts under", "label", "The issuer on Assets, or itself without one. Mortgages are apart from bonds.",
                    'IF({kind}="mortgage","mortgage: ","")&IF({asset.issuer}="",{asset_id},{asset.issuer})', width=36),
                Col("single", "One name (1 = yes)", "integer", "A bond, collateralized loan or mortgage that stands for one name on Assets.",
                    'IF(AND({asset.names}=1,OR({kind}="bond",{kind}="clo",{kind}="mortgage")),1,0)'),
                Col("best", "In the best class (1 = yes)", "integer", "Designation 1.A to 1.G, or a mortgage of category CM1.",
                    'IF(OR(LEFT({designation},2)="1.",AND({kind}="mortgage",{asset.rating}="CM1")),1,0)'),
                Col("issuer_given", "Assets names its issuer (1 = yes)", "integer", "For anything but cash that stands for a name.",
                    'IF(AND({asset.names}>0,{kind}<>"cash",{asset.issuer}<>""),1,0)'),
                Col("block_names", "Its block names issuers (1 = yes)", "integer", "Whether any asset of the block does.",
                    "IF(SUMIF({block_all},{block},{issuer_given_all})>0,1,0)"),
                Col("ranked", "Makes its name larger (1 = yes)", "integer", "One name, outside the best class, in a block that names issuers.",
                    "{single}*(1-{best})*{block_names}"),
                Col("again_factor", "Factor if charged again", "factor", "Its factor once more, both together up to the cap on Factors.",
                    "{single}*MAX(MIN({factor},F_concentration_cap-{factor}),0)"))),
            Part("How many issuers it adds to its block", "R1", (
                Col("bond_name", "Bond that stands for names (1 = yes)", "integer", "Bonds and collateralized loans.",
                    'IF(AND({asset.names}>0,OR({kind}="bond",{kind}="clo")),1,0)'),
                Col("one_issuer", "Bond of one issuer (1 = yes)", "integer", "It stands for one name on Assets.",
                    "IF(AND({bond_name}=1,{asset.names}=1),1,0)"),
                Col("seen", "Such bonds so far with its name", "integer", "In the same block, down to this row.",
                    "SUMIFS({one_issuer_so_far},{block_so_far},{block},{name_so_far},{name})"),
                Col("counted", "Issuers it adds", "integer", "Its names when it stands for many; 1 for the first bond of an issuer.",
                    "{block_names}*IF({asset.names}>1,{bond_name}*{asset.names},IF({seen}=1,{one_issuer},0))"))),
        ), (Part("Amounts by year-end", "R1", (
            Col("book", "Book value", "dollars", "From Book values, at least 0.", f"MAX({at_date % 'book'},0)"),
            Col("charge", "Charge", "dollars", "Book value x factor.", "{book}*{factor}"),
            Col("taxed", "Taxed part of the charge", "dollars", "Charge x share of the tax rate it is relieved of.", "{charge}*{tax_share}"),
            Col("above", "Book value over what it can be repaid at", "dollars",
                "From the month it can be repaid early. The amount is on Repayment amounts.",
                f'IF(AND({{asset.repaid_from}}<>"",INDEX(Month_list,{{no}})>={{asset.repaid_from}}),MAX({{book}}-{at_date % "back"},0),0)'),
            Col("amount", "What its name is ranked by", "dollars", "Book value, for one that makes its name larger.", "{book}*{ranked}"),
            Col("again", "Charged again", "dollars", "Book value x factor if charged again: for the ten largest names.", "{book}*{again_factor}"))),),
            {"Asset_block": "block", "Asset_kind": "kind", "Asset_name": "name", "Issuers_added": "counted", "Charge": "charge",
             "Taxed_charge": "taxed",
             "Above_repayment": "above"}, book=book, back=back)

    # -- what a block is charged on -----------------------------------------------------------

    def exposures(self) -> List[Part]:
        def own(name: str) -> str:
            return f"INDEX({{own.{name}_all}},{{row}})"
        added = "Its assets' at the date, from Asset charges, added up."
        return [
            Part("The charge on its assets, before tax", "R1", (
                *(Col(f"{kind}_charge", label, "dollars", added, self.total_of_assets("Charge", f'(Asset_kind="{kind}")'), again=k > 0)
                  for k, (kind, label) in enumerate(CHARGES)),
                Col("tax_base", "Part of the charges the tax rate comes off", "dollars", added, self.total_of_assets("Taxed_charge")),
                Col("callable_excess", "Callable assets", "dollars", "Half of the book value over what they can be repaid at.",
                    f"F_callable*{self.total_of_assets('Above_repayment')}"))),
            Part("What its liability is charged on", "R2", (
                self.input_row(self.tables["own"]),
                *(Col(name, heading, "dollars", "From Liabilities.", own(name), again=j > 0) for j, (name, heading) in enumerate(LIABILITY)))),
            Part("Its balance sheet", "T8", tuple(Col(name, heading, "dollars", "From Liabilities.", own(name), again=j > 0)
                                                  for j, (name, heading) in enumerate(BALANCES))),
            Part("The year before", "R3", tuple(
                Col(f"{name}_prior", f"{heading} of the year before", "dollars", "From the row before on Liabilities. 0 at the first year-end.",
                    f"IF({{no}}>1,INDEX({{own.{name}_all}},{{row}}-1),0)", again=name != "ltc_premium")
                for name, heading in (("ltc_premium", "Long-term care premium"), ("ltc_claims", "Long-term care claims")))),
            Part("Issuers of its bonds", "R1", (
                Col("issuers", "Number of issuers", "integer", "What its assets add on Asset charges. 0: they are not named.",
                    "SUMIF(Asset_block,{block},Issuers_added)"),
                Col("unnamed", "Its issuers are not known (1 = yes)", "integer", "It has none counted.", "IF({issuers}=0,1,0)"))),
        ]

    def between(self) -> None:
        self.names_sheet("Issuers", "What each name's assets come to outside the best class, and what charging it again adds, by block and date ($).",
                         "R1",
                         "amount", "again", "Amount", "Charged again")

    # -- the formula ------------------------------------------------------------------------------

    def steps(self) -> List[Part]:
        average, inside = self.factors.average, "({sizes}>0)*1"
        by_band = "The average over the bands on Factors that it fills."
        level = "{authorized_control_level}"
        return [
            Part("For the number of issuers", "R5", (
                Col("not_known", "Blocks whose issuers are not known", "integer", "Of those in the set.", self.of_blocks("unnamed", inside),
                    array=True),
                Col("blocks_issuers", "Issuers of its blocks", "integer", "Added up over the blocks in the set.", self.of_blocks("issuers", inside),
                    array=True),
                Col("issuers", "Number of issuers", "integer", "The company's if given on Choices, else the blocks'. 0: not known.",
                    "IF(Company_issuers>0,Company_issuers,IF({not_known}>0,0,{blocks_issuers}))"),
                Col("issuer_factor", "Factor for the number of issuers", "factor", f"{by_band} The highest if not known.",
                    average("issuer_size", "{issuers}")),
                Col("issuer_risk", "Charge for the number of issuers", "dollars", "Bond charge x (factor - 1), after tax.",
                    "(1-Tax_rate)*({issuer_factor}-1)*{bond_charge}"))),
            self.ten_largest("R5", "concentration_risk", "Charge on the ten largest again",
                             "What charging the ten largest names again adds, after tax.",
                             "(1-Tax_rate)*"),
            Part("C-1o: assets", "R5", (
                Col("charges", "Charges on the assets", "dollars", "The five kinds added up, before tax.",
                    "+".join(f"{{{kind}_charge}}" for kind, _ in CHARGES)),
                Col("asset_risk", "C-1o: assets", "dollars", "Charges - tax rate x taxed part + number of issuers + ten largest.",
                    "{charges}-Tax_rate*{tax_base}+{issuer_risk}+{concentration_risk}"))),
            Part("C-2: mortality and longevity", "R3", (
                Col("mortality_size", "Net amount at risk that sets the factor", "dollars", "The set's, or the whole company's on Choices if larger.",
                    "MAX({amount_at_risk},Company_at_risk)"),
                Col("mortality_factor", "Mortality factor", "factor", "The average over the bands on Factors in use that it fills.",
                    average("mortality", "{mortality_size}")),
                Col("mortality_risk", "C-2: mortality", "dollars", "Net amount at risk x factor, after tax.",
                    "(1-Tax_rate)*{amount_at_risk}*{mortality_factor}"),
                Col("longevity_size", "Payout annuity reserve that sets the factor", "dollars",
                    "The set's, or the whole company's on Choices if larger.",
                    "MAX({longevity_reserve},Company_longevity)"),
                Col("longevity_factor", "Longevity factor", "factor", by_band, average("longevity", "{longevity_size}")),
                Col("longevity_risk", "C-2: longevity", "dollars", "Payout annuity reserve x factor, after tax.",
                    "(1-Tax_rate)*{longevity_reserve}*{longevity_factor}"))),
            Part("C-2: long-term care and specified disease", "R3", (
                Col("two_years", "Two years to average (1 = yes)", "integer", "There are premiums, and claims are not negative, this year and last.",
                    "IF(AND({ltc_premium}>0,{ltc_claims}>=0,{ltc_premium_prior}>0,{ltc_claims_prior}>=0),1,0)"),
                Col("loss_ratio", "Average loss ratio", "percent", "Claims / premiums of this year and last, averaged.",
                    "IF({two_years}=1,({ltc_claims}/{ltc_premium}+{ltc_claims_prior}/{ltc_premium_prior})/2,0)"),
                Col("claims_charged", "Claims charged", "dollars", "Premium x average loss ratio; this year's claims without two years to average.",
                    "MAX(IF({two_years}=1,{ltc_premium}*{loss_ratio},{ltc_claims}),0)"),
                Col("premium_factor", "Factor on premium", "factor", by_band, average("ltc_premium", "{ltc_premium}")),
                Col("factor_with", "Factor on claims, with premiums", "factor", by_band, average("ltc_claims", "{claims_charged}")),
                Col("factor_without", "Factor on claims, without premiums", "factor", by_band, average("ltc_claims_no_premium", "{claims_charged}")),
                Col("claims_factor", "Factor on claims", "factor", "The one for a set with premiums or without.",
                    "IF({ltc_premium}>0,{factor_with},{factor_without})"),
                Col("care", "Long-term care before tax", "dollars", "Premium x factor + claims charged x factor + claim reserve x factor.",
                    "{ltc_premium}*{premium_factor}+{claims_charged}*{claims_factor}+{ltc_claim_reserve}*F_ltc_claim_reserve"),
                Col("disease", "Specified disease", "dollars", "Premium x factor + a flat amount + claim reserve x factor.",
                    "{disease_premium}*F_disease_premium+IF({disease_premium}>0,F_disease_flat,0)+{disease_claim_reserve}*F_disease_claim_reserve"),
                Col("health_risk", "C-2: long-term care and specified disease", "dollars", "Long-term care after tax + specified disease.",
                    "(1-Tax_rate)*{care}+{disease}"))),
            Part("C-2: insurance", "R3", (
                Col("insurance_risk", "C-2: insurance", "dollars", "Square root of (M^2 + L^2 - 2 x 25% x M x L) + health.", INSURANCE),)),
            Part("C-3a: interest rates, and C-4a: business", "R4", (
                Col("annuity_interest_risk", "Annuities: interest rates", "dollars", "Reserves by class of risk x the factors in use, after tax.",
                    "(1-Tax_rate)*({annuity_low_risk}*F_rates_low+{annuity_medium_risk}*F_rates_medium+{annuity_high_risk}*F_rates_high)"),
                Col("life_interest_risk", "Life insurance: interest rates", "dollars", "Reserve x the factor in use for low risk, after tax.",
                    "(1-Tax_rate)*{life_low_risk}*F_rates_low"),
                Col("interest_rate_risk", "C-3a: interest rates", "dollars", "Annuities + life insurance + callable assets.",
                    "{annuity_interest_risk}+{life_interest_risk}+{callable_excess}"),
                Col("business_risk", "C-4a: business", "dollars", "Life and annuity premium x factor + health premium x factor, after tax.",
                    "(1-Tax_rate)*({life_premium}*F_business_life+{health_premium}*F_business_health)"))),
            Part("Capital needed", "R5, R6", (
                Col("rbc_after_covariance", "RBC after covariance", "dollars", "C-4a + square root of ((C-1o + C-3a)^2 + C-2^2).", COVARIANCE),
                Col("operational_risk", "Operational risk", "dollars", "3% of it less C-4a, at least 0.", OPERATIONAL),
                Col("authorized_control_level", "Authorized control level", "dollars", "Half of both.", CONTROL),
                Col("required_capital", "Capital needed at the target", "dollars", "Target x authorized control level.", f"Target_ratio*{level}"))),
            Part("Negative IMR that counts", "R7, T9", imr_steps(f"{{{_IMR}}}", "{surplus_before_limits}", level)),
            Part("Deferred tax that counts", "R7, T7", deferred_tax_steps(f"{{{DEFERRED_TAX}}}", f"{{{_SOON_3}}}", f"{{{_SOON_1}}}", level)),
            Part("Capital held, and the ratio", "R6", (
                Col("total_adjusted_capital", "Total adjusted capital", "dollars", "Surplus before deferred tax + deferred tax that counts.",
                    "{before_tax_asset}+{admitted_deferred_tax}"),
                Col("rbc_ratio", "Ratio to authorized control level", "percent", "Total adjusted capital / authorized control level.",
                    f"IF({level}>0,{{total_adjusted_capital}}/{level},0)"),
                Col("action_ratio", "Ratio to company action level", "percent", "Half of it: company action level is twice authorized control level.",
                    "{rbc_ratio}/2"),
                Col("excess_capital", "Capital above the target", "dollars", "Total adjusted capital - capital needed.",
                    "{total_adjusted_capital}-{required_capital}"))),
        ]

    # -- Step R6: the tests ----------------------------------------------------------------------------

    def tests(self) -> List[Tuple[StepSheet, str, str]]:
        """The level of action with the trend test, and whether annuities need cash flow testing."""
        n, words = (self.B + 1) * self.D, [f'"{what}"' for _, what in reversed(ACTION_LEVELS)]
        sheet = StepSheet(
            self.book, "Tests",
            "The level of action, with the trend test, and whether annuities need cash flow testing, for each block and the company at every "
            "year-end.", "The rows are the first ones of Cases.", "No.", (
                Part("The block and the date", "", (
                    Col("what", "Block", "label", "", "{cases.what}", width=26),
                    Col("no", "No. of the year-end", "integer", "From Cases.", "{cases.no}", width=11),
                    Col("date", "Year-end", "date", "From Cases.", "{cases.date}", width=13))),
                Part("The trend test", "R6", (
                    Col("capital", "Total adjusted capital", "dollars", "From Cases.", "{cases.total_adjusted_capital}"),
                    Col("control", "Authorized control level", "dollars", "From Cases.", "{cases.authorized_control_level}"),
                    Col("margin", "Margin", "dollars", "Capital less authorized control level.", "{capital}-{control}"),
                    Col("fall_1", "Its fall in a year", "dollars", "From the year-end before, at least 0.",
                        "IF({no}>1,MAX({margin_before}-{margin},0),0)"),
                    Col("fall_3", "A third of its fall in three years", "dollars", "From three year-ends before, at least 0.",
                        "IF({no}>3,MAX({margin_3_before}-{margin},0)/3,0)"),
                    Col("after", "Capital after the larger fall", "dollars", "Capital less the larger of the two.",
                        "{capital}-MAX({fall_1},{fall_3})"),
                    Col("trend", "The test calls for action (1 = yes)", "integer",
                        "Capital is below the first multiple on Choices, and after the fall the second.",
                        "IF(AND({capital}<Trend_below*{control},{after}<Trend_floor*{control}),1,0)"))),
                Part("The level of action", "R6", (
                    Col("levels", "How many levels it is at or under", "integer", "Of the four multiples of the authorized control level on Choices.",
                        "+".join(f"({{capital}}<=Level_{name}*{{control}})" for name in ("mandatory", "authorized", "regulatory", "company"))),
                    Col("action", "Level of action", "text", "None of them: what the trend test says. One is company action, four mandatory control.",
                        f'CHOOSE({{levels}}+1,IF({{trend}}=1,"company action (trend)","none"),{",".join(words)})', width=26))),
                Part("Cash flow testing of annuities", "R6", (
                    Col("risks", "The risks added up", "dollars", "Assets, insurance, interest rates and business, from Cases.",
                        "{cases.asset_risk}+{cases.insurance_risk}+{cases.interest_rate_risk}+{cases.business_risk}"),
                    Col("share", "Interest rate risk's share", "percent", "C-3a / the risks added up.",
                        "IF({risks}>0,{cases.interest_rate_risk}/{risks},0)"),
                    Col("stressed_rates", "C-1o and C-3a, stressed", "dollars", "With so many times the annuities' interest rate risk added.",
                        "{cases.asset_risk}+{cases.interest_rate_risk}+Interest_stress*{cases.annuity_interest_risk}"),
                    Col("stressed", "RBC, stressed", "dollars", "C-4a + square root of ((C-1o and C-3a, stressed)^2 + C-2^2).",
                        "{cases.business_risk}+SQRT({stressed_rates}^2+{cases.insurance_risk}^2)"),
                    Col("stress", "Capital over stressed RBC", "percent", "Total adjusted capital / RBC, stressed.",
                        "{capital}/MAX({stressed},0.01)"),
                    Col("needed", "Cash flow testing needed", "text",
                        "With annuities, and the share over the limit or capital under the stressed RBC.",
                        'IF(AND({cases.annuity_interest_risk}>0,OR({share}>Interest_share_limit,{stress}<1)),"yes","no")')))),
            n, width=17, height=66, kind="result", start=1, frozen=4)
        sheet.write(cases=self.table)
        return [(sheet, "after", "capital_after_trend"), (sheet, "action", "action_level"), (sheet, "share", "interest_share"),
                (sheet, "stress", "interest_stress_ratio"), (sheet, "needed", "cash_flow_testing_needed")]

    # -- Step V3 ------------------------------------------------------------------------------------------

    def sources(self) -> List[Tuple[str, str]]:
        """The authorized control level with the blocks taken into one company a step at a time: each step's fall is a source."""
        names = ("asset_risk", "interest_rate_risk", "mortality_risk", "longevity_risk", "health_risk", "insurance_risk", "business_risk",
                 "rbc_after_covariance", "operational_risk", "authorized_control_level")
        by_key = {column.key: column for part in self.formula for column in part.columns}
        control = {"rbc_after_covariance": COVARIANCE, "operational_risk": OPERATIONAL, "authorized_control_level": CONTROL}
        together = {name: self.of_company(name) for name in ("asset_risk", "interest_rate_risk")}

        def added(*which: str) -> dict:
            return {name: self.added(name) for name in which}
        sheet = self.sources_sheet(
            ("The blocks' own requirements added up", "Their risks added up, then the formula", "The company's own asset and interest rate risk",
             "Mortality and longevity added up, then set against each other", "The company's own factors: its requirement"),
            [by_key[name] for name in names], [
                added("authorized_control_level"), {**added("asset_risk", "interest_rate_risk", "insurance_risk", "business_risk"), **control},
                {**added("insurance_risk", "business_risk"), **together, **control},
                {**added("mortality_risk", "longevity_risk", "health_risk", "business_risk"), **together, "insurance_risk": INSURANCE, **control},
                {"authorized_control_level": self.of_company("authorized_control_level")}],
            (Col("target", "At the target", "dollars", "Target x authorized control level.", "Target_ratio*{authorized_control_level}"),
             Col("saved", "Fall from the stage above", "dollars", "At the target.", "{target_before}-{target}")))
        return [(name, sheet.grids["saved"].at(1 + i)) for i, name in enumerate((
            "Asset and interest rate risk against insurance risk", "Large exposures and number of issuers", "Mortality against longevity",
            "Lower factors for a larger amount at risk"))]


__all__ = ["write_us_capital"]
