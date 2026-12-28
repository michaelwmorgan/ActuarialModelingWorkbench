"""The sample company's policies, which several test files take a few of: by product, at the later of its valuation dates or at another."""

import pandas as pd

from amw.core import read_model_points
from amw.runner.company_files import default_companies_root

SAMPLE = default_companies_root() / "sample"
FILES = {"myga": "annuities", "prt": "pensions", "whole_life": "whole_life", "ltc": "long_term_care"}


def sample_policies(product: str, date: str = "2026-12-31") -> pd.DataFrame:
    """The policies of a block as they are read, with what a blank is taken as."""
    return read_model_points(SAMPLE / date / "policies" / f"{FILES[product]}.csv")
