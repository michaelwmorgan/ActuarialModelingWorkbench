"""
amw.runner.company_files
========================
**Reads a company from its folder.**

Inputs : a company's folder, by path or by its name under `inputs/companies/`: a folder for each valuation date, with a
         `company.json` and the files it names (each block's policies and assets), and the assumption sets beside them.
Calc   : each block's best estimate basis from its assumption set, with the multiples and expenses given; the economic
         scenarios; and the choices of each regime. A setting that does not exist or is not of its kind, and a cell that cannot
         be right, are refused with where they are; a column that looks misspelled gives a warning.
Outputs: a `Company`, ready to run.

Upstream  : the files; `amw.assumptions` (`build_basis`), `amw.assets` (the inventory and the scenarios).
Downstream: `company` (the run), `what_if` (the what-ifs of the same `company.json`), `review`, `amw.audit`.
Back-trace: `inputs/companies/README.md` (every setting); `docs/guide.md`.
"""

from __future__ import annotations

import difflib
import json
import re
import warnings
from collections import abc
from contextlib import contextmanager
from dataclasses import MISSING, fields, is_dataclass, replace
from pathlib import Path
from textwrap import shorten
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple, Union, get_args, get_origin, get_type_hints

import pandas as pd

from amw.assets import (
    AssetSchema,
    EconomicScenario,
    InvestmentExpenses,
    PrepaymentAssumptions,
    SbaAssetRules,
    coerce_assets,
    load_economic_scenarios,
    read_assets,
    shifted_scenarios,
)
from amw.assumptions import build_basis, treasury_spot_curve
from amw.core import (
    MONTHS_PER_YEAR,
    PRODUCT_REGISTRY,
    IncomeTax,
    ModelPointSchema,
    PolicyExpense,
    assumption_multiples,
    coerce_model_points,
    inputs_root,
    read_model_points,
)
from amw.projection import ProjectionEngine, get_product
from amw.runner.admitted_assets import ImrLimits
from amw.runner.bscr import BscrRules
from amw.runner.company import Block, Company
from amw.runner.distributable import DividendRules
from amw.runner.rbc import RbcRules


def default_companies_root() -> Path:
    """`<repo>/inputs/companies`: a folder for each company."""
    return inputs_root() / "companies"


#: The settings of `company.json` that are choices of a rules class, and the class.
RULES = {"income_tax": IncomeTax, "imr_limits": ImrLimits, "rbc": RbcRules, "bscr": BscrRules, "dividends": DividendRules,
         "investment_expenses": InvestmentExpenses, "prepayment": PrepaymentAssumptions, "sba_rules": SbaAssetRules}
#: The other settings, each with its kind as a class would declare it.
_COMPANY_SETTINGS = {"name": str, "notes": Any, "blocks": Mapping[str, Mapping[str, Any]], "scenarios": Mapping[str, Any], "years": int,
                     "what_ifs": Sequence[Mapping[str, Any]], **dict.fromkeys(RULES, Any)}
_BLOCK_SETTINGS = {"product": str, "model_points": str, "assets": str, "assumption_set": Optional[str], "cover": Optional[float],
                   "multipliers": Mapping[str, float], "policy_expense": Any, "prior_year_premium": Optional[float],
                   "prior_year_claims": Optional[float], "opening_imr": float, "opening_imr_months": int,
                   "opening_acquisition_expense": Optional[Mapping[str, float]], "notes": Any}
#: Those that a `Block` takes as they are.
_BLOCK_AMOUNTS = ("cover", "prior_year_premium", "prior_year_claims", "opening_imr", "opening_imr_months", "opening_acquisition_expense")
_STORED_SCENARIOS = {"set": str, "names": Sequence[str]}
_SHIFTED_SCENARIOS = {"treasury_month": str, "credit_set": str, "credit_scenario": str, "shifts": Mapping[str, float], "over_months": int,
                      "floor": float}
#: The name of a valuation's folder: its date.
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
#: The kinds of a single value, in words.
_IN_WORDS = {bool: "true or false", int: "a whole number", float: "a number", str: "text in quotes", type(None): "null"}


@contextmanager
def reading(where: str) -> Iterator[None]:
    """Say where in a company's files a mistake is, in front of what it is."""
    try:
        yield
    except (KeyError, OSError, ValueError) as error:
        raise ValueError(f"{where}: {error.args[0] if isinstance(error, KeyError) else error}") from error


def _is_of(kind: Any, value: Any) -> bool:
    """Whether a value of `company.json` is of the kind that a setting is declared with, such as `Optional[float]`."""
    outer, inner = get_origin(kind), get_args(kind)
    if outer is Union:
        return any(_is_of(one, value) for one in inner)
    if outer in (tuple, abc.Sequence):
        kinds = inner if outer is tuple and Ellipsis not in inner else inner[:1] * len(value) if isinstance(value, list) else ()
        return isinstance(value, list) and len(value) == len(kinds) and all(map(_is_of, kinds, value))
    if outer is abc.Mapping or is_dataclass(kind):
        return isinstance(value, Mapping) and all(_is_of(inner[1], one) for one in value.values() if inner)
    if kind in (int, float) and isinstance(value, bool):
        return False
    return kind not in _IN_WORDS or isinstance(value, (int, float) if kind is float else kind)


def _in_words(kind: Any) -> str:
    """The same kind for a person, as it is written in the file; blank for one that a file cannot have."""
    outer, inner = get_origin(kind), get_args(kind)
    if outer is Union:
        return ", or ".join(words for words in map(_in_words, inner) if words)
    if outer in (tuple, abc.Sequence):
        return f"a list in brackets, each {_in_words(inner[0])}"
    if outer is abc.Mapping and inner[1] in _IN_WORDS:
        return f"names in braces, each with {_in_words(inner[1])}"
    return "settings by name in braces" if outer is abc.Mapping or is_dataclass(kind) else _IN_WORDS.get(kind, "")


def check_settings(given: Mapping[str, Any], known: Mapping[str, Any], needed: Sequence[str] = ()) -> None:
    """Refuse a setting of `company.json` that would be ignored, one that is not of the kind that `known` declares, such as "8%" for a
    number, and one missing that is `needed`."""
    if not isinstance(given, Mapping):
        raise ValueError(f"it must be settings by name in braces, and it is {json.dumps(given)}.")
    unknown, missing = sorted(set(given) - set(known)), [name for name in needed if name not in given]
    if unknown:
        raise ValueError(f"unknown setting {unknown}. It takes {sorted(known)}.")
    if missing:
        raise ValueError(f"it needs {missing}.")
    for name, value in given.items():
        if not _is_of(known[name], value):
            raise ValueError(f"`{name}` must be {_in_words(known[name])}, and it is {shorten(json.dumps(value), 100)}.")


def read_options(kind: type, given: Any) -> Any:
    """A rules class from its settings; `false` or `null` leaves it out."""
    if given is None or given is False:
        return None
    check_settings(given, get_type_hints(kind), [f.name for f in fields(kind) if f.default is MISSING and f.default_factory is MISSING])
    return kind(**{name: tuple(value) if isinstance(value, list) else value for name, value in given.items()})


def read_rules(given: Mapping[str, Any]) -> Dict[str, Any]:
    """The rules classes among some settings (`"rbc"`, `"income_tax"` and so on), as `Company` takes
    them."""
    out = {}
    for name in [n for n in given if n in RULES]:
        with reading(name):
            out[name] = read_options(RULES[name], given[name])
    return out


def read_block_files(folder: Path, given: Mapping[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """A block's policies and assets as its files have them, with no default filled in. The policies
    are a file, or a folder with a `manifest.json`."""
    policies = folder / given["model_points"]
    if not policies.exists():
        raise FileNotFoundError(f"no policy file or folder {given['model_points']!r} in {folder}.")
    return read_model_points(policies, coerce=False), read_assets(folder / given["assets"], coerce=False)


def likely_misspelled(given: Iterable[str], readable: Iterable[str]) -> Dict[str, str]:
    """The columns of a file that nothing reads and that look like one it does not have:
    `{"acount_value": "account_value"}`. One that another product reads is no mistake."""
    given, readable = list(given), list(readable)
    absent = [c for c in readable if c not in given]
    known = {*readable, *(column for product in PRODUCT_REGISTRY for column in PRODUCT_REGISTRY.get(product).policy_columns)}
    near = {c: difflib.get_close_matches(str(c).strip().lower(), absent, n=1, cutoff=0.8) for c in given if c not in known}
    return {c: found[0] for c, found in near.items() if found}


def _assumption_set(folder: Path, name: Optional[str]) -> Optional[str]:
    """A block's assumption set: the folder of that name, counted from the `company.json`'s (`../assumptions/whole_life_2026`),
    where there is one, or else the set of that name in `inputs/assumptions/`."""
    own = folder / name if name else None
    return str(own.resolve()) if own is not None and (own / "manifest.json").exists() else name


def read_block(folder: Path, name: str, given: Mapping[str, Any]) -> Block:
    """One block of a `company.json`: its in-force file, assumption set and assets."""
    check_settings(given, _BLOCK_SETTINGS, needed=("product", "model_points", "assets"))
    policies, assets = read_block_files(folder, given)
    product = get_product(given["product"])
    if "product" not in policies:
        policies["product"] = product.name
    others = sorted(set(policies["product"].astype(str)) - {product.name})
    if others:
        raise ValueError(f"its product is {product.name!r}, and its policy file has {others}. Each product needs a block of its own.")
    for file, columns, readable in (("policy", policies.columns, [*ModelPointSchema.REQUIRED, *product.policy_columns]),
                                    ("asset", assets.columns, AssetSchema.ALL_COLUMNS)):
        for column, meant in likely_misspelled(columns, readable).items():
            warnings.warn(f"Block {name!r}: nothing reads the column `{column}` of the {file} file. Is it `{meant}`?", stacklevel=4)
    basis = build_basis("best_estimate", assumption_set=_assumption_set(folder, given.get("assumption_set")))
    if given.get("policy_expense"):
        with reading("policy_expense"):
            basis = replace(basis, policy_expense=read_options(PolicyExpense, given["policy_expense"]))
    if given.get("multipliers"):
        with reading("multipliers"):
            basis = replace(basis, overlays=assumption_multiples(given["multipliers"]))
    with reading(f"policies ({given['model_points']})"):
        points = coerce_model_points(policies)
    with reading(f"assets ({given['assets']})"):
        holdings = coerce_assets(assets)
    return Block(points, basis, product, ProjectionEngine(), assets=holdings, **{name: given[name] for name in _BLOCK_AMOUNTS if name in given})


def read_scenarios(given: Mapping[str, Any]) -> Dict[str, EconomicScenario]:
    """The economic scenarios of a `company.json`: a stored set (`{"set": "illustrative"}`), or
    today's Treasury curve moved by each of `shifts` over `over_months`, with a stored
    scenario's credit spreads and default rates."""
    if "set" in given:
        check_settings(given, _STORED_SCENARIOS)
        return _stored_scenarios(given["set"], given.get("names"))
    check_settings(given, _SHIFTED_SCENARIOS, needed=("treasury_month",))
    curve = treasury_spot_curve(given["treasury_month"])
    credit = _stored_scenarios(given.get("credit_set"), [given.get("credit_scenario", "base")])
    options = {k: given[k] for k in ("over_months", "floor") if k in given}
    return shifted_scenarios(next(iter(credit.values())), curve.tenor_years * MONTHS_PER_YEAR, curve.rates[0], given.get("shifts", {"level": 0.0}),
                             **options)


def _stored_scenarios(set_name: Optional[str], names: Optional[Sequence[str]]) -> Dict[str, EconomicScenario]:
    """Those of a stored set by name, or all of them."""
    stored = load_economic_scenarios(set_name)
    unknown = [name for name in names or () if name not in stored]
    if unknown:
        raise ValueError(f"the set {set_name or 'by default'!r} has no scenario {unknown}. It has {list(stored)}.")
    return {name: stored[name] for name in names or stored}


def _valuation_folder(folder: Union[str, Path]) -> Path:
    """The folder with the `company.json`: `folder` itself, or the latest of the valuation dates in it. It is a path, or a name
    under `inputs/companies/`."""
    for path in (Path(folder), default_companies_root() / folder):
        if (path / "company.json").exists():
            return path
        dates = sorted(file.parent for file in path.glob("*/company.json") if _DATE.fullmatch(file.parent.name))
        if dates:
            return dates[-1]
    raise FileNotFoundError(f"No company.json in {folder} or in {default_companies_root() / folder}, nor in a folder there that is named "
                            "by its valuation date, such as 2026-12-31.")


def read_settings(folder: Union[str, Path]) -> Tuple[Path, Dict[str, Any]]:
    """The folder of a company's valuation and what its `company.json` says. `folder` is the company's, for the latest valuation
    date in it, or that of one date (`sample/2025-12-31`): a path, or a name under `inputs/companies/`."""
    path = _valuation_folder(folder)
    with reading("company.json"):
        given = json.loads((path / "company.json").read_text(encoding="utf-8"))
        check_settings(given, _COMPANY_SETTINGS, needed=("blocks", "scenarios"))
    return path, given


def read_company(folder: Union[str, Path]) -> Company:
    """A company from its folder, a path or a name under `inputs/companies/`: at the latest valuation date in it (`sample`), or at
    the one named (`sample/2025-12-31`). A folder named by a date takes only policies valued on it.

    `company.json` names the blocks (product, in-force file, assumption set, asset file, and the
    assets as a multiple of the reserve), the scenarios and the choices of each regime;
    `inputs/companies/README.md` lists every setting."""
    path, given = read_settings(folder)
    blocks = {}
    for name, block in given["blocks"].items():
        with reading(f"company.json, block {name!r}"):
            blocks[name] = read_block(path, name, block)
    with reading("company.json, scenarios"):
        scenarios = read_scenarios(given["scenarios"])
    for name, block in blocks.items():
        with reading(f"company.json, block {name!r}, assets"):
            for rating in sorted(set(block.assets["rating"]) - {"cash"}):
                next(iter(scenarios.values())).spread(0, rating)                 # refuses one that the scenarios have no spread for
    with reading("company.json"):
        dated = path.resolve().name if _DATE.fullmatch(path.resolve().name) else None
        company = Company(name=given.get("name", path.resolve().parent.name if dated else path.name), blocks=blocks, scenarios=scenarios,
                          years=given.get("years", 10), **read_rules(given))
        if dated and company.valuation_date != dated:
            raise ValueError(f"its folder is for {dated}, and the policies' valuation_date is {company.valuation_date}.")
        return company


__all__ = ["RULES", "check_settings", "default_companies_root", "likely_misspelled", "read_block", "read_block_files", "read_company", "read_options",
           "read_rules", "read_scenarios", "read_settings", "reading"]
