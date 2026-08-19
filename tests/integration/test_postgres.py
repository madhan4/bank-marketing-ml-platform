import os
import uuid

import pytest

from bank_marketing.api.database import (
    get_prediction_event,
    init_db,
    store_prediction_event,
    update_prediction_outcome,
)


pytestmark = pytest.mark.skipif(
    os.getenv(
        "RUN_INTEGRATION_TESTS"
    ) != "1",

    reason=(
        "Integration tests disabled."
    ),
)


def test_prediction_postgres_round_trip():

    init_db()


    prediction_id = str(
        uuid.uuid4()
    )


    store_prediction_event(
        prediction_id=
            prediction_id,

        model_version="1",

        approved_input_features={
            "age": 35
        },

        prediction=1,

        probability=0.73,

        threshold=0.30,
    )


    event = get_prediction_event(
        prediction_id
    )


    assert event is not None

    assert event.prediction == 1

    assert event.actual_outcome is None


    updated = (
        update_prediction_outcome(
            prediction_id,
            "yes",
        )
    )


    assert updated is True


    event = get_prediction_event(
        prediction_id
    )


    assert (
        event.actual_outcome
        == "yes"
    )