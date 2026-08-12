# src/bank_marketing/training/baseline.py

# DummyClassifier is a deliberately simple classifier.
# It does not learn meaningful relationships between features and the target.
# We use it to establish a minimum baseline that real models must beat.
from sklearn.dummy import DummyClassifier

# These metrics help us evaluate the baseline.
#
# accuracy_score:
# percentage of all predictions that are correct.
#
# precision_score:
# out of customers predicted as "yes", how many were actually "yes".
#
# recall_score:
# out of all actual "yes" customers, how many we successfully found.
#
# f1_score:
# balances precision and recall into one number.
#
# confusion_matrix:
# shows true positives, false positives, true negatives, and false negatives.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Pipeline lets us connect preprocessing and the classifier into one object.
#
# The flow becomes:
#
# raw features
#     ↓
# preprocessing
#     ↓
# classifier
from sklearn.pipeline import Pipeline

# Import the reusable preprocessing function we created in Stage 7.
# We do not rewrite numerical or categorical preprocessing here.
# This avoids duplicated preprocessing logic across different models.
from bank_marketing.features.preprocessing import build_preprocessor


def build_baseline_pipeline() -> Pipeline:
    """
    Build the complete preprocessing + baseline classifier pipeline.
    """

    # Create a fresh preprocessor containing:
    #
    # numerical pipeline
    #   -> median imputation
    #   -> scaling
    #
    # categorical pipeline
    #   -> missing-value handling
    #   -> one-hot encoding
    preprocessor = build_preprocessor()

    # DummyClassifier(strategy="most_frequent") always predicts the class
    # that appears most often in the training target.
    #
    # In our dataset, "no" is around 88% of the target.
    # Therefore this classifier will likely predict "no" for every customer.
    #
    # This is useful because it demonstrates why accuracy can be misleading:
    # a useless model can still get around 88% accuracy on an imbalanced dataset.
    baseline_classifier = DummyClassifier(
        strategy="most_frequent"
    )

    # Combine preprocessing and the classifier into one complete Pipeline.
    #
    # When we later call:
    #
    # baseline_pipeline.fit(X_train, y_train)
    #
    # sklearn automatically performs:
    #
    # preprocessor.fit_transform(X_train)
    #          ↓
    # baseline_classifier.fit(processed_X_train, y_train)
    #
    # We therefore do not manually preprocess the training data here.
    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", baseline_classifier),
        ]
    )

    return baseline_pipeline


def evaluate_baseline(
    baseline_pipeline: Pipeline,
    X_val,
    y_val,
) -> dict:
    """
    Evaluate the fitted baseline pipeline on validation data.
    """

    # predict() automatically runs X_val through the already-fitted
    # preprocessing pipeline first.
    #
    # During prediction sklearn uses:
    #
    # preprocessor.transform(X_val)
    #          ↓
    # classifier.predict(processed_X_val)
    #
    # It does NOT fit preprocessing again on validation data.
    y_pred = baseline_pipeline.predict(X_val)

    # Because our target values are strings ("yes" and "no"),
    # pos_label="yes" tells sklearn that "yes" is the positive class.
    #
    # zero_division=0 prevents warnings if the DummyClassifier predicts
    # zero positive customers. In that case precision becomes 0 instead
    # of producing a divide-by-zero warning.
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

    # labels=["no", "yes"] guarantees a consistent matrix layout:
    #
    #                 Predicted no   Predicted yes
    #
    # Actual no            TN             FP
    # Actual yes           FN             TP
    confusion = confusion_matrix(
        y_val,
        y_pred,
        labels=["no", "yes"],
    )

    # Store all results together so other training code can reuse them later.
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion,
    }

    return metrics