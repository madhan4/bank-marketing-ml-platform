# src/bank_marketing/training/tracking.py

import subprocess

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.metrics import ConfusionMatrixDisplay

from bank_marketing.config.settings import (
    settings,
)


# ---------------------------------------------------------
# MLflow configuration
# ---------------------------------------------------------

MLFLOW_TRACKING_URI = (
    settings.mlflow_tracking_uri
)

EXPERIMENT_NAME = (
    "bank-marketing-classification"
)


def configure_mlflow() -> None:
    """
    Configure the Python MLflow client.

    This function tells our Python code
    which MLflow Tracking Server to use
    and which MLflow experiment to use.
    """

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )


def get_git_commit() -> str:
    """
    Return the current Git commit hash.

    This lets us know exactly which code version
    produced a particular MLflow run.
    """

    try:

        result = subprocess.run(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return result.stdout.strip()

    except subprocess.SubprocessError:

        return "unknown"


def get_model_parameters(
    pipeline,
) -> dict:
    """
    Extract the parameters of the classifier
    inside our sklearn Pipeline.

    Pipeline structure:

        preprocessor
             ↓
        classifier
    """

    classifier = pipeline.named_steps[
        "classifier"
    ]

    parameters = classifier.get_params(
        deep=False
    )

    return parameters


def log_feature_configuration(
    numerical_features: list[str],
    categorical_features: list[str],
) -> None:
    """
    Store the feature configuration
    as an MLflow artifact.
    """

    feature_configuration = {

        "numerical_features":
            numerical_features,

        "categorical_features":
            categorical_features,

        "excluded_features": [
            "duration",
        ],

        "target":
            "y",
    }


    # Creates:
    #
    # metadata/
    # └── feature_configuration.json
    #
    # inside the current MLflow run.

    mlflow.log_dict(
        feature_configuration,
        "metadata/feature_configuration.json",
    )


def log_confusion_matrix(
    confusion_matrix,
    model_name: str,
) -> None:
    """
    Convert the confusion matrix into an image
    and store it as an MLflow artifact.
    """

    display = ConfusionMatrixDisplay(
        confusion_matrix=
            confusion_matrix,

        display_labels=[
            "no",
            "yes",
        ],
    )


    fig, ax = plt.subplots()


    display.plot(
        ax=ax,
        values_format="d",
    )


    ax.set_title(
        f"{model_name} - "
        "Validation Confusion Matrix"
    )


    # Creates:
    #
    # plots/
    # └── confusion_matrix.png

    mlflow.log_figure(
        fig,
        "plots/confusion_matrix.png",
    )


    plt.close(
        fig
    )


def log_experiment(
    model_name: str,
    pipeline,
    metrics: dict,
    model_parameters: dict,
    dataset_hash: str,
    numerical_features: list[str],
    categorical_features: list[str],
    training_duration_seconds: float,
) -> None:
    """
    Log one completed model experiment
    into the CURRENT ACTIVE MLflow run.

    Important:

    This function DOES NOT train the model.

    Training already happened with:

        pipeline.fit(...)

    Evaluation already happened with:

        evaluate_model(...)

    This function only records the results.
    """


    # ---------------------------------------------------------
    # 1. TAGS / REPRODUCIBILITY INFORMATION
    # ---------------------------------------------------------

    mlflow.set_tag(
        "model_name",
        model_name,
    )


    mlflow.set_tag(
        "git_commit",
        get_git_commit(),
    )


    mlflow.set_tag(
        "dataset_sha256",
        dataset_hash,
    )


    # ---------------------------------------------------------
    # 2. MODEL PARAMETERS
    # ---------------------------------------------------------

    # Example:
    #
    # C = 1.0
    # max_iter = 1000
    # random_state = 42
    # solver = lbfgs
    #
    # These describe HOW the model was configured.

    mlflow.log_params(
        model_parameters
    )


    # ---------------------------------------------------------
    # 3. MODEL METRICS
    # ---------------------------------------------------------

    validation_metrics = {

        "accuracy":
            metrics[
                "accuracy"
            ],

        "precision":
            metrics[
                "precision"
            ],

        "recall":
            metrics[
                "recall"
            ],

        "f1":
            metrics[
                "f1"
            ],

        "training_duration_seconds":
            training_duration_seconds,
    }


    mlflow.log_metrics(
        validation_metrics
    )


    # ---------------------------------------------------------
    # 4. FEATURE CONFIGURATION
    # ---------------------------------------------------------

    log_feature_configuration(
        numerical_features=
            numerical_features,

        categorical_features=
            categorical_features,
    )


    # ---------------------------------------------------------
    # 5. CONFUSION MATRIX ARTIFACT
    # ---------------------------------------------------------

    log_confusion_matrix(
        confusion_matrix=
            metrics[
                "confusion_matrix"
            ],

        model_name=
            model_name,
    )


    # ---------------------------------------------------------
    # 6. COMPLETE TRAINED MODEL PIPELINE
    # ---------------------------------------------------------

    # We save the complete fitted sklearn Pipeline:
    #
    # fitted preprocessing
    #        +
    # trained classifier
    #
    # We explicitly use cloudpickle here.
    #
    # MLflow's default skops serializer was rejecting
    # numpy.dtype inside our fitted sklearn pipeline.
    #
    # Because this model is created by our own trusted
    # training code, we use cloudpickle for this project.

    mlflow.sklearn.log_model(
        sk_model=
            pipeline,

        name=
            "model",

        serialization_format=
            "cloudpickle",
    )