# src/bank_marketing/data/schema.py


# Columns that must exist in the training dataset.
REQUIRED_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
]


# Numeric columns expected from the raw dataset.
NUMERIC_COLUMNS = [
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous",
]


# Categorical columns expected from the raw dataset.
CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
    "y",
]


# The target is especially strict.
TARGET_COLUMN = "y"

VALID_TARGET_VALUES = {
    "yes",
    "no",
}


# Fields that should never contain negative values.
NON_NEGATIVE_COLUMNS = [
    "duration",
    "campaign",
    "previous",
]


# Known categories from the current Bank Marketing data contract.
EXPECTED_CATEGORIES = {
    "marital": {
        "married",
        "single",
        "divorced",
    },
    "default": {
        "yes",
        "no",
    },
    "housing": {
        "yes",
        "no",
    },
    "loan": {
        "yes",
        "no",
    },
    "contact": {
        "cellular",
        "telephone",
        "unknown",
    },
    "month": {
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    },
    "y": {
        "yes",
        "no",
    },
}