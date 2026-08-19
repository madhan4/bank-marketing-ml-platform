from bank_marketing.features.preprocessing import (
    build_preprocessor,
)


def test_preprocessor_transforms_data(
    tiny_training_data,
):

    X, _ = tiny_training_data


    preprocessor = (
        build_preprocessor()
    )


    transformed = (
        preprocessor.fit_transform(
            X
        )
    )


    assert transformed.shape[0] == len(
        X
    )


    assert transformed.shape[1] > 0