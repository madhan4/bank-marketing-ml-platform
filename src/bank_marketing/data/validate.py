# src/bank_marketing/data/validate.py

# pandas is needed because our validation functions receive a pandas DataFrame,
# inspect column data types, count nulls and duplicates, and check actual values.
import pandas as pd

# Path helps us build file paths safely instead of writing Windows-specific
# paths such as C:\Users\...\data\raw\bank-full.csv.
from pathlib import Path

# These values come from schema.py.
# schema.py defines WHAT valid data should look like.
# validate.py uses those rules to CHECK whether actual data follows them.
from bank_marketing.data.schema import (
    EXPECTED_CATEGORIES,
    NON_NEGATIVE_COLUMNS,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    VALID_TARGET_VALUES,
)


# We create our own exception type instead of using a generic ValueError.
# Later, when the training pipeline fails, seeing "DataValidationError"
# immediately tells us that the failure came from bad input data.
class DataValidationError(Exception):
    """Raised when critical training-data validation checks fail."""

    pass


def check_required_columns(df: pd.DataFrame) -> list[str]:
    """Return errors for required columns that are missing."""

    # We collect validation errors instead of immediately raising an exception.
    # This allows one validation run to report several problems together.
    errors = []

    # REQUIRED_COLUMNS contains what we expect.
    # df.columns contains what actually arrived.
    #
    # Set subtraction gives us columns that should exist but do not.
    #
    # Example:
    # expected = {"age", "job", "y"}
    # actual   = {"age", "y"}
    #
    # result = {"job"}
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    # An empty set evaluates to False.
    # Therefore this block only runs when at least one required column is missing.
    if missing_columns:
        errors.append(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # The caller receives every required-column error we found.
    return errors


def check_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return errors when expected numeric columns are not numeric."""

    errors = []

    # Go through every column our schema says should contain numeric values.
    for column in NUMERIC_COLUMNS:

        # If the column itself is missing, do not check its dtype here.
        # check_required_columns() already handles missing columns.
        if column not in df.columns:
            continue

        # df[column] gives us one pandas Series.
        #
        # is_numeric_dtype() checks whether pandas sees that Series as numeric,
        # such as int64 or float64.
        #
        # "25" stored as text would not satisfy this check.
        if not pd.api.types.is_numeric_dtype(df[column]):
            errors.append(
                f"Column '{column}' must be numeric, "
                f"but found dtype '{df[column].dtype}'."
            )

    return errors


def check_null_values(
    df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Check missing values and separate errors from warnings."""

    # Critical problems go into errors.
    # Non-critical problems go into warnings.
    errors = []
    warnings = []

    # We inspect every actual column in the incoming DataFrame.
    for column in df.columns:

        # df[column].isna() produces True/False for every row.
        # sum() counts the True values, which gives us the number of nulls.
        null_count = int(df[column].isna().sum())

        # If this column has no missing values, nothing else needs to happen.
        if null_count == 0:
            continue

        # Missing target values are critical because supervised training needs
        # the correct answer for each labeled training example.
        if column == TARGET_COLUMN:
            errors.append(
                f"Target column '{TARGET_COLUMN}' contains "
                f"{null_count} null values."
            )

        # Missing feature values may later be handled through preprocessing
        # with an imputer, so for now they are warnings rather than failures.
        else:
            warnings.append(
                f"Column '{column}' contains "
                f"{null_count} null values."
            )

    return errors, warnings


def check_duplicate_rows(df: pd.DataFrame) -> list[str]:
    """Return a warning when duplicate rows exist."""

    warnings = []

    # df.duplicated() marks rows that exactly duplicate a previous row.
    # sum() counts how many duplicate rows exist.
    duplicate_count = int(df.duplicated().sum())

    # We only report duplicates here.
    # Validation should not silently delete or modify raw data.
    if duplicate_count > 0:
        warnings.append(
            f"Dataset contains {duplicate_count} duplicate rows."
        )

    return warnings


def check_non_negative_columns(
    df: pd.DataFrame,
) -> list[str]:
    """Return errors for negative values in non-negative columns."""

    errors = []

    # These are fields that our contract says should never be negative.
    for column in NON_NEGATIVE_COLUMNS:

        if column not in df.columns:
            continue

        # df[column] < 0 creates True for every negative value.
        # sum() therefore tells us how many invalid negative records exist.
        negative_count = int((df[column] < 0).sum())

        if negative_count > 0:
            errors.append(
                f"Column '{column}' contains "
                f"{negative_count} negative values."
            )

    return errors


def check_target_values(df: pd.DataFrame) -> list[str]:
    """Validate that the target contains only allowed values."""

    errors = []

    # If y is missing completely, check_required_columns() will report it.
    # We return here so we do not try to access a column that does not exist.
    if TARGET_COLUMN not in df.columns:
        return errors

    # dropna() removes nulls only for this comparison.
    # We are NOT changing the DataFrame.
    #
    # unique() gives distinct target values.
    # set() makes category comparison easy.
    actual_values = set(df[TARGET_COLUMN].dropna().unique())

    # Example:
    #
    # actual  = {"yes", "no", "maybe"}
    # allowed = {"yes", "no"}
    #
    # invalid = {"maybe"}
    invalid_values = actual_values - VALID_TARGET_VALUES

    # Unexpected target values are critical.
    # The meaning of class 0 and class 1 must never silently change.
    if invalid_values:
        errors.append(
            f"Target column '{TARGET_COLUMN}' contains invalid values: "
            f"{sorted(invalid_values)}. "
            f"Expected only: {sorted(VALID_TARGET_VALUES)}."
        )

    return errors


def check_expected_categories(
    df: pd.DataFrame,
) -> list[str]:
    """Return warnings for unexpected feature categories."""

    warnings = []

    # EXPECTED_CATEGORIES is a dictionary.
    #
    # Example:
    # {
    #     "marital": {"married", "single", "divorced"},
    #     "loan": {"yes", "no"}
    # }
    #
    # .items() gives us both the column name and its expected values.
    for column, expected_values in EXPECTED_CATEGORIES.items():

        if column not in df.columns:
            continue

        # Target categories are handled separately and strictly.
        # We do not want both a warning and an error for the same bad y value.
        if column == TARGET_COLUMN:
            continue

        actual_values = set(df[column].dropna().unique())

        # Values that exist in the real data but are absent from the contract
        # are treated as warnings for normal features.
        unexpected_values = actual_values - expected_values

        if unexpected_values:
            warnings.append(
                f"Column '{column}' contains unexpected categories: "
                f"{sorted(unexpected_values)}."
            )

    return warnings


def validate_dataframe(df: pd.DataFrame) -> None:
    """
    Validate training data against the project's data contract.

    This function coordinates all individual checks.
    It is the main validation entry point that other pipeline components
    will call later.

    Raises:
        DataValidationError:
            When one or more critical validation checks fail.
    """

    errors = []
    warnings = []

    # Each validation function returns its own findings.
    # extend() adds every returned item into the main errors list.
    errors.extend(check_required_columns(df))
    errors.extend(check_numeric_columns(df))
    errors.extend(check_non_negative_columns(df))
    errors.extend(check_target_values(df))

    # This check returns TWO lists, so we unpack both results.
    null_errors, null_warnings = check_null_values(df)

    errors.extend(null_errors)
    warnings.extend(null_warnings)

    warnings.extend(check_duplicate_rows(df))
    warnings.extend(check_expected_categories(df))

    # Warnings are visible, but they do not stop execution.
    if warnings:
        print("\nDATA VALIDATION WARNINGS")

        for warning in warnings:
            print(f"- {warning}")

    # Critical errors cause fail-fast behavior.
    if errors:

        # Convert several error strings into one readable multi-line message.
        formatted_errors = "\n".join(
            f"- {error}" for error in errors
        )

        # Raising an exception stops normal execution.
        # Later, our training pipeline will therefore never train on data that
        # violates critical parts of the contract.
        raise DataValidationError(
            f"\nData validation failed:\n{formatted_errors}"
        )

    # We only reach this line when there were zero critical errors.
    print("\nData validation passed.")


def main() -> None:
    """Load the current raw dataset and validate it."""

    # __file__ is the location of this validate.py file.
    #
    # Current location:
    # src/bank_marketing/data/validate.py
    #
    # parents[0] -> data
    # parents[1] -> bank_marketing
    # parents[2] -> src
    # parents[3] -> project root
    #
    # Therefore parents[3] brings us back to:
    # bank-marketing-ml-platform/
    project_root = Path(__file__).resolve().parents[3]

    # Build the path to the immutable raw dataset.
    # Using / with Path objects works correctly across operating systems.
    raw_file_path = project_root / "data" / "raw" / "bank-full.csv"

    print(f"Loading raw dataset from: {raw_file_path}")

    # UCI's bank-full.csv uses semicolons instead of commas.
    # read_csv() loads the file into a pandas DataFrame.
    #
    # This is only reading the raw file.
    # We are not modifying or overwriting it.
    df = pd.read_csv(raw_file_path, sep=";")

    print(f"Rows: {len(df)}, Columns: {len(df.columns)}")

    # Pass the DataFrame into the validation entry point.
    # If critical problems exist, DataValidationError will stop execution.
    validate_dataframe(df)


# Python sets __name__ to "__main__" when this file is executed directly.
#
# Example:
# python -m bank_marketing.data.validate
#
# If another module imports validate_dataframe(), this block does not run.
if __name__ == "__main__":
    main()