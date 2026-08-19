import os

import pytest

from bank_marketing.inference.predict import (
    load_production_model,
)


pytestmark = pytest.mark.skipif(
    os.getenv(
        "RUN_INTEGRATION_TESTS"
    ) != "1",

    reason=(
        "Integration tests disabled."
    ),
)


def test_champion_model_loads():

    model, version = (
        load_production_model()
    )


    assert model is not None

    assert version is not None

    assert hasattr(
        model,
        "predict_proba",
    )