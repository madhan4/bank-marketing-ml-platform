# src/bank_marketing/training/experiments.py

# LogisticRegression gives us a strong, interpretable linear baseline.
from sklearn.linear_model import LogisticRegression

# RandomForestClassifier gives us a tree-based model that can capture
# nonlinear relationships and feature interactions.
from sklearn.ensemble import RandomForestClassifier

# HistGradientBoostingClassifier is a gradient-boosted tree model available
# directly inside scikit-learn.
from sklearn.ensemble import HistGradientBoostingClassifier

# These are the same evaluation metrics we used for the DummyClassifier.
# We keep the evaluation consistent so model comparisons are fair.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Pipeline combines our reusable preprocessor with whichever model
# we are currently experimenting with.
from sklearn.pipeline import Pipeline

# Reuse the exact same preprocessing logic from Stage 7.
# This ensures every model sees the same processed training data.
from bank_marketing.features.preprocessing import build_preprocessor


def build_model_pipeline(model) -> Pipeline:
    """
    Build a complete preprocessing + classifier pipeline.

    The model is passed into this function, which means the same
    training architecture can be reused for Logistic Regression,
    Random Forest, Gradient Boosting, or future models.
    """

    # Create a fresh preprocessor for this experiment.
    #
    # Each experiment should have its own unfitted preprocessing object
    # so model experiments remain independent from one another.
    preprocessor = build_preprocessor()

    # Combine the preprocessor and the supplied classifier.
    #
    # Later:
    #
    # pipeline.fit(X_train, y_train)
    #
    # automatically becomes:
    #
    # preprocessing.fit_transform(X_train)
    #              ↓
    # model.fit(processed_X_train, y_train)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    return pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_val,
    y_val,
) -> dict:
    """
    Evaluate a fitted model pipeline on validation data.
    """

    # predict() first transforms X_val using the preprocessing rules
    # learned from X_train, then sends the processed values to the model.
    y_pred = pipeline.predict(X_val)

    # Calculate the same metrics for every experiment.
    #
    # pos_label="yes" means we care about customers who actually subscribe.
    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val,
        y_pred,
        pos_label="yes",
        zero_division=0,
    )

    recall = recall_score(
        y_val,
        y_pred,
        pos_label="yes",
        zero_division=0,
    )

    f1 = f1_score(
        y_val,
        y_pred,
        pos_label="yes",
        zero_division=0,
    )

    confusion = confusion_matrix(
        y_val,
        y_pred,
        labels=["no", "yes"],
    )

    # Return everything in one dictionary so results can later be
    # recorded, compared, saved, or logged by an experiment tracker.
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion,
    }


def get_models() -> dict:
    """
    Return the controlled set of models for Stage 9 experiments.
    """

    # We intentionally keep this model set small.
    #
    # The goal is not to try every algorithm available.
    # We want a controlled comparison between:
    #
    # 1. Linear model
    # 2. Bagging/tree ensemble
    # 3. Gradient-boosted trees
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),

        "gradient_boosting": HistGradientBoostingClassifier(
            random_state=42,
        ),
    }

    return models