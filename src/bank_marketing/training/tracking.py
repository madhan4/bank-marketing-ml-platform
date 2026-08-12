# src/bank_marketing/training/tracking.py

# json lets us save experiment metadata in a human-readable format.
import json

# subprocess lets Python run a Git command so we can record
# exactly which code version produced the experiment.
import subprocess

# datetime gives us the experiment timestamp.
from datetime import datetime, timezone

# Path helps us build safe filesystem paths.
from pathlib import Path

# joblib is commonly used to save fitted scikit-learn pipelines.
# The saved artifact will contain both:
#
# preprocessing
# +
# trained classifier
#
# inside one object.
import joblib


def get_git_commit() -> str:
    """
    Return the current Git commit hash.

    This tells us exactly which version of the source code
    was used for the experiment.
    """

    try:
        # git rev-parse HEAD asks Git for the current commit hash.
        #
        # capture_output=True means Python captures the command output.
        #
        # text=True returns text instead of raw bytes.
        #
        # check=True raises an error if the Git command fails.
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )

        # strip() removes the newline character Git prints at the end.
        return result.stdout.strip()

    except subprocess.SubprocessError:
        # If Git information cannot be read, we still allow the
        # experiment to be saved, but mark the version as unknown.
        return "unknown"


def save_experiment(
    model_name: str,
    pipeline,
    metrics: dict,
    model_parameters: dict,
    dataset_hash: str,
    numerical_features: list[str],
    categorical_features: list[str],
    output_directory: Path,
) -> Path:
    """
    Save experiment metadata and the fitted model pipeline.
    """

    # Create the output directory if it does not already exist.
    #
    # parents=True creates missing parent directories if necessary.
    #
    # exist_ok=True prevents an error if the directory already exists.
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Create a UTC timestamp for this experiment.
    #
    # Example:
    # 20260811T055500Z
    #
    # We use UTC so experiment timestamps remain consistent
    # regardless of where the training job runs.
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    # Create a unique experiment name.
    #
    # Example:
    # random_forest_20260811T055500Z
    experiment_name = f"{model_name}_{timestamp}"

    # Define where the trained pipeline will be saved.
    model_path = (
        output_directory
        / f"{experiment_name}.joblib"
    )

    # Define where experiment metadata will be saved.
    metadata_path = (
        output_directory
        / f"{experiment_name}.json"
    )

    # Save the COMPLETE fitted sklearn pipeline.
    #
    # This contains:
    #
    # fitted numerical preprocessing
    # fitted categorical preprocessing
    # fitted classifier
    #
    # Later we can load one artifact and call predict()
    # without rebuilding preprocessing manually.
    joblib.dump(
        pipeline,
        model_path,
    )

    # confusion_matrix is currently a NumPy array.
    #
    # JSON cannot directly save NumPy arrays,
    # so we convert it into a regular Python list.
    confusion_matrix = metrics[
        "confusion_matrix"
    ].tolist()

    # Build the experiment record.
    experiment_metadata = {
        "experiment_name": experiment_name,
        "model_name": model_name,

        # Exact parameters used by the classifier.
        "model_parameters": model_parameters,

        # SHA-256 fingerprint from Stage 3.
        # This tells us exactly which raw dataset version was used.
        "dataset_hash": dataset_hash,

        # Exact Git commit that produced this experiment.
        "git_commit": get_git_commit(),

        # Store the feature configuration so we know exactly
        # which raw features were sent into preprocessing.
        "feature_configuration": {
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
        },

        # Store validation metrics.
        "metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "confusion_matrix": confusion_matrix,
        },

        # Store where the trained pipeline artifact lives.
        "model_artifact": str(model_path),

        # Record when the experiment was created.
        "created_at_utc": timestamp,
    }

    # Write the experiment metadata as formatted JSON.
    #
    # indent=4 makes it easy for humans to read.
    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_metadata,
            file,
            indent=4,
        )

    # Return the metadata path so the caller knows
    # where the experiment record was stored.
    return metadata_path