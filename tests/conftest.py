import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

SRC_PATH = (
    PROJECT_ROOT / "src"
)


if str(SRC_PATH) not in sys.path:

    sys.path.insert(
        0,
        str(SRC_PATH),
    )


@pytest.fixture
def valid_customer():

    return {
        "age": 35,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 2500,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "may",
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }


@pytest.fixture
def tiny_training_data():

    rows = [
        {
            "age": 30,
            "job": "management",
            "marital": "single",
            "education": "tertiary",
            "default": "no",
            "balance": 1000,
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "day": 10,
            "month": "may",
            "campaign": 1,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown",
        },

        {
            "age": 50,
            "job": "technician",
            "marital": "married",
            "education": "secondary",
            "default": "no",
            "balance": 500,
            "housing": "no",
            "loan": "no",
            "contact": "telephone",
            "day": 12,
            "month": "jun",
            "campaign": 2,
            "pdays": 20,
            "previous": 1,
            "poutcome": "failure",
        },

        {
            "age": 40,
            "job": "student",
            "marital": "single",
            "education": "tertiary",
            "default": "no",
            "balance": 4000,
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": 5,
            "month": "mar",
            "campaign": 1,
            "pdays": 10,
            "previous": 2,
            "poutcome": "success",
        },

        {
            "age": 45,
            "job": "blue-collar",
            "marital": "married",
            "education": "primary",
            "default": "no",
            "balance": 100,
            "housing": "yes",
            "loan": "yes",
            "contact": "unknown",
            "day": 20,
            "month": "jul",
            "campaign": 4,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown",
        },
    ]


    X = pd.DataFrame(
        rows
    )


    y = pd.Series(
        [
            "yes",
            "no",
            "yes",
            "no",
        ]
    )


    return X, y