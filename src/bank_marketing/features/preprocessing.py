# src/bank_marketing/features/preprocessing.py

# ColumnTransformer lets us apply different preprocessing steps
# to different groups of columns.
#
# Example:
# numerical columns   -> numerical pipeline
# categorical columns -> categorical pipeline
from sklearn.compose import ColumnTransformer

# SimpleImputer handles missing values.
#
# We do not want missing-value logic scattered across training and inference.
# Putting the imputer inside the pipeline guarantees the same rule is used
# every time the model receives data.
from sklearn.impute import SimpleImputer

# Pipeline chains several transformations together in a fixed order.
#
# Example:
# missing-value treatment -> scaling
#
# The output from one step automatically becomes the input to the next step.
from sklearn.pipeline import Pipeline

# OneHotEncoder converts categorical text values into numeric columns.
#
# StandardScaler standardizes numerical features so they are roughly
# centered around 0 with comparable scales.
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# These are the numerical features that remain after removing:
# y        -> target
# duration -> leakage
NUMERICAL_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
]


# These are categorical input features available at prediction time.
CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]


def build_preprocessor() -> ColumnTransformer:
    """
    Build and return the reusable preprocessing object.

    The object is not fitted here.
    It only defines the preprocessing architecture.
    """

    # The numerical pipeline performs transformations in this exact order.
    numerical_pipeline = Pipeline(
        steps=[
            # If a numerical value is missing, replace it with the median
            # calculated from the TRAINING data.
            #
            # Median is often more robust than mean when numerical features
            # contain skewness or large outliers.
            ("imputer", SimpleImputer(strategy="median")),

            # StandardScaler learns the training mean and standard deviation,
            # then scales numerical values using those learned parameters.
            #
            # This is useful for models such as Logistic Regression.
            ("scaler", StandardScaler()),
        ]
    )

    # The categorical pipeline handles text/category columns.
    categorical_pipeline = Pipeline(
        steps=[
            # If an actual pandas missing value appears in a categorical column,
            # replace it with the most frequent training value.
            #
            # Note:
            # the string "unknown" is NOT a pandas null.
            # We currently keep "unknown" as a legitimate category.
            ("imputer", SimpleImputer(strategy="most_frequent")),

            # OneHotEncoder converts categories into model-friendly numeric
            # indicator columns.
            #
            # handle_unknown="ignore" is extremely important for production.
            #
            # Suppose training saw:
            # job = technician, admin, management
            #
            # Later production receives:
            # job = content_creator
            #
            # Without handle_unknown="ignore", prediction could crash.
            #
            # With it, sklearn safely represents that unseen category without
            # changing the fitted preprocessing structure.
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    # ColumnTransformer combines both branches into one preprocessing object.
    #
    # NUMERICAL_FEATURES are sent only through numerical_pipeline.
    #
    # CATEGORICAL_FEATURES are sent only through categorical_pipeline.
    #
    # remainder="drop" means any column not explicitly listed here will not
    # be passed to the model.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor