"""Numerical checks against stored experimental outcomes, not mirrored formulas."""
from pathlib import Path
import json
import pytest
from scripts.check_reference_cases import check_case

CASES=json.loads((Path(__file__).parents[1]/'examples/reference_cases.json').read_bytes())['cases']


@pytest.mark.parametrize('case',CASES,ids=lambda c:f"{c['regime']}-{c['structure']}-{c['arm']}-{c['seed']}-{c['setting']}")
def test_frozen_numerical_case(case):
    check_case(case)
