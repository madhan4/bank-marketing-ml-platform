# src/bank_marketing/inference/predict.py

from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow import MlflowClient

from bank_marketing.config.settings import (
    settings,
)

from bank_marketing.features.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)


# ---------------------------------------------------------
# MLFLOW / MODEL CONFIGURATION
# ---------------------------------------------------------

MLFLOW_TRACKING_URI = (
    settings.mlflow_tracking_uri
)

REGISTERED_MODEL_NAME = (
    settings.model_name
)

MODEL_ALIAS = (
    settings.model_alias
)

SELECTED_THRESHOLD = (
    settings.prediction_threshold
)


# ---------------------------------------------------------
# MODEL URI
# ---------------------------------------------------------

MODEL_URI = (
    f"models:/"
    f"{REGISTERED_MODEL_NAME}"
    f"@{MODEL_ALIAS}"
)


# ---------------------------------------------------------
# EXPECTED INPUT FEATURES
# ---------------------------------------------------------

EXPECTED_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)


# ---------------------------------------------------------
# CONTROLLED INFERENCE ERROR
# ---------------------------------------------------------

class PredictionError(Exception):
    """
    Raised when prediction cannot be completed safely.
    """

    pass


# ---------------------------------------------------------
# LOAD REGISTERED MODEL
# ---------------------------------------------------------

def load_production_model():
    """
    Load the currently configured model from
    MLflow Model Registry.

    Returns:
        tuple:
            fitted sklearn pipeline
            registered model version
    """

    try:

        # -------------------------------------------------
        # 1. Tell MLflow which tracking server to use
        # -------------------------------------------------

        mlflow.set_tracking_uri(
            MLFLOW_TRACKING_URI
        )


        # -------------------------------------------------
        # 2. Create MLflow Registry client
        # -------------------------------------------------

        client = MlflowClient()


        # -------------------------------------------------
        # 3. Ask the Model Registry which version
        #    currently owns the configured alias
        # -------------------------------------------------

        model_version = (
            client.get_model_version_by_alias(
                name=
                    REGISTERED_MODEL_NAME,

                alias=
                    MODEL_ALIAS,
            )
        )


        # -------------------------------------------------
        # 4. Load the fitted sklearn Pipeline
        # -------------------------------------------------

        model = mlflow.sklearn.load_model(
            MODEL_URI
        )


        # -------------------------------------------------
        # 5. Return model + exact registry version
        # -------------------------------------------------

        return (
            model,
            str(
                model_version.version
            ),
        )


    except Exception as error:

        raise PredictionError(
            "Could not load the configured model "
            "from MLflow Model Registry."
        ) from error


# ---------------------------------------------------------
# VALIDATE INPUT
# ---------------------------------------------------------

def validate_customer_data(
    customer_data: dict[str, Any],
) -> None:
    """
    Validate the incoming customer feature structure.
    """

    # -----------------------------------------------------
    # 1. Input must be a dictionary
    # -----------------------------------------------------

    if not isinstance(
        customer_data,
        dict,
    ):

        raise PredictionError(
            "customer_data must be a dictionary."
        )


    # -----------------------------------------------------
    # 2. Collect provided feature names
    # -----------------------------------------------------

    provided_features = set(
        customer_data.keys()
    )


    # -----------------------------------------------------
    # 3. Collect expected feature names
    # -----------------------------------------------------

    expected_features = set(
        EXPECTED_FEATURES
    )


    # -----------------------------------------------------
    # 4. Find required features that are missing
    # -----------------------------------------------------

    missing_features = (
        expected_features
        - provided_features
    )


    # -----------------------------------------------------
    # 5. Find features that should not be present
    # -----------------------------------------------------

    unexpected_features = (
        provided_features
        - expected_features
    )


    # -----------------------------------------------------
    # 6. Reject missing features
    # -----------------------------------------------------

    if missing_features:

        raise PredictionError(
            "Missing required features: "
            f"{sorted(missing_features)}"
        )


    # -----------------------------------------------------
    # 7. Reject unexpected features
    # -----------------------------------------------------

    if unexpected_features:

        raise PredictionError(
            "Unexpected features: "
            f"{sorted(unexpected_features)}"
        )


# ---------------------------------------------------------
# CONVERT INPUT TO DATAFRAME
# ---------------------------------------------------------

def customer_to_dataframe(
    customer_data: dict[str, Any],
) -> pd.DataFrame:
    """
    Convert one customer dictionary into
    a one-row pandas DataFrame.
    """

    customer_df = pd.DataFrame(
        [
            customer_data
        ]
    )


    # -----------------------------------------------------
    # Force the same column order expected
    # by the project's model pipeline.
    # -----------------------------------------------------

    customer_df = customer_df[
        EXPECTED_FEATURES
    ]


    return customer_df


# ---------------------------------------------------------
# MAIN PREDICTION FUNCTION
# ---------------------------------------------------------

def predict_customer(
    customer_data: dict[str, Any],
) -> dict:
    """
    Predict whether one customer is likely to
    subscribe to the term deposit.

    Returns:
        {
            "prediction": 0 or 1,
            "subscription_probability": float,
            "model_version": str,
            "threshold": float
        }
    """

    try:

        # -------------------------------------------------
        # 1. Validate feature structure
        # -------------------------------------------------

        validate_customer_data(
            customer_data
        )


        # -------------------------------------------------
        # 2. Convert dictionary -> DataFrame
        # -------------------------------------------------

        customer_df = (
            customer_to_dataframe(
                customer_data
            )
        )


        # -------------------------------------------------
        # 3. Load configured model from MLflow
        # -------------------------------------------------

        model, model_version = (
            load_production_model()
        )


        # -------------------------------------------------
        # 4. Find the "yes" probability column
        # -------------------------------------------------

        class_labels = (
            model.classes_
        )


        yes_class_index = (
            list(
                class_labels
            ).index(
                "yes"
            )
        )


        # -------------------------------------------------
        # 5. Generate probabilities
        # -------------------------------------------------

        probabilities = (
            model.predict_proba(
                customer_df
            )
        )


        # -------------------------------------------------
        # 6. Extract probability for class "yes"
        # -------------------------------------------------

        subscription_probability = float(
            probabilities[
                0,
                yes_class_index,
            ]
        )


        # -------------------------------------------------
        # 7. Apply configured prediction threshold
        # -------------------------------------------------

        prediction = int(
            subscription_probability
            >= SELECTED_THRESHOLD
        )


        # -------------------------------------------------
        # 8. Return structured prediction result
        # -------------------------------------------------

        return {
            "prediction":
                prediction,

            "subscription_probability":
                subscription_probability,

            "model_version":
                model_version,

            "threshold":
                SELECTED_THRESHOLD,
        }


    except PredictionError:

        raise


    except Exception as error:

        raise PredictionError(
            "Prediction failed."
        ) from error