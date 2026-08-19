from sklearn.linear_model import (
    LogisticRegression,
)

from bank_marketing.training.experiments import (
    build_model_pipeline,
)


def test_prediction_probability_shape(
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
            X.iloc[:1]
        )
    )


    assert probabilities.shape == (
        1,
        2,
    )