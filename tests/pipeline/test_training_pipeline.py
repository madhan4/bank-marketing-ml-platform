import pandas as pd

from sklearn.linear_model import (
    LogisticRegression,
)

from bank_marketing.training.experiments import (
    build_model_pipeline,
)


def test_training_completes(
    tiny_training_data,
):

    X, y = tiny_training_data


    pipeline = (
        build_model_pipeline(
            LogisticRegression(
                max_iter=1000
            )
        )
    )


    pipeline.fit(
        X,
        y,
    )


    assert hasattr(
        pipeline.named_steps[
            "classifier"
        ],
        "classes_",
    )


def test_expected_input_features_exist(
    tiny_training_data,
):

    X, _ = tiny_training_data


    expected = {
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
        "campaign",
        "pdays",
        "previous",
        "poutcome",
    }


    assert set(
        X.columns
    ) == expected


def test_probability_output_shape(
    tiny_training_data,
):

    X, y = tiny_training_data


    pipeline = (
        build_model_pipeline(
            LogisticRegression(
                max_iter=1000
            )
        )
    )


    pipeline.fit(
        X,
        y,
    )


    probabilities = (
        pipeline.predict_proba(
            X
        )
    )


    assert probabilities.shape == (
        len(X),
        2,
    )


def test_unknown_category_is_handled(
    tiny_training_data,
):

    X, y = tiny_training_data


    pipeline = (
        build_model_pipeline(
            LogisticRegression(
                max_iter=1000
            )
        )
    )


    pipeline.fit(
        X,
        y,
    )


    new_customer = (
        X.iloc[[0]].copy()
    )


    new_customer.loc[
        new_customer.index[0],
        "job",
    ] = "brand_new_job"


    probabilities = (
        pipeline.predict_proba(
            new_customer
        )
    )


    assert probabilities.shape == (
        1,
        2,
    )