from unittest.mock import MagicMock

import numpy as np

from fastapi.testclient import (
    TestClient,
)

import bank_marketing.api.app as app_module


def create_fake_model():

    model = MagicMock()

    model.classes_ = np.array(
        [
            "no",
            "yes",
        ]
    )

    model.predict_proba.return_value = (
        np.array(
            [
                [
                    0.20,
                    0.80,
                ]
            ]
        )
    )

    return model


def configure_test_app(
    monkeypatch,
):

    fake_model = (
        create_fake_model()
    )


    monkeypatch.setattr(
        app_module,
        "load_production_model",
        lambda: (
            fake_model,
            "1",
        ),
    )


    monkeypatch.setattr(
        app_module,
        "init_db",
        lambda: None,
    )


    monkeypatch.setattr(
        app_module,
        "store_prediction_event",
        lambda **kwargs: None,
    )


    monkeypatch.setattr(
        app_module,
        "update_prediction_latency",
        lambda **kwargs: None,
    )


    monkeypatch.setattr(
        app_module,
        "update_prediction_outcome",
        lambda **kwargs: True,
    )


def test_health_endpoint(
    monkeypatch,
):

    configure_test_app(
        monkeypatch
    )


    with TestClient(
        app_module.app
    ) as client:

        response = client.get(
            "/health/live"
        )


        assert response.status_code == 200


def test_valid_prediction_returns_200(
    monkeypatch,
    valid_customer,
):

    configure_test_app(
        monkeypatch
    )


    with TestClient(
        app_module.app
    ) as client:

        response = client.post(
            "/predict",
            json=valid_customer,
        )


        assert response.status_code == 200

        body = response.json()

        assert body[
            "prediction"
        ] == 1

        assert (
            "prediction_id"
            in body
        )


def test_invalid_input_returns_422(
    monkeypatch,
    valid_customer,
):

    configure_test_app(
        monkeypatch
    )


    invalid_customer = (
        valid_customer.copy()
    )

    invalid_customer[
        "age"
    ] = 500


    with TestClient(
        app_module.app
    ) as client:

        response = client.post(
            "/predict",
            json=invalid_customer,
        )


        assert response.status_code == 422


def test_missing_field_returns_422(
    monkeypatch,
    valid_customer,
):

    configure_test_app(
        monkeypatch
    )


    invalid_customer = (
        valid_customer.copy()
    )

    invalid_customer.pop(
        "job"
    )


    with TestClient(
        app_module.app
    ) as client:

        response = client.post(
            "/predict",
            json=invalid_customer,
        )


        assert response.status_code == 422


def test_model_unavailable_returns_503(
    monkeypatch,
    valid_customer,
):

    monkeypatch.setattr(
        app_module,
        "init_db",
        lambda: None,
    )


    monkeypatch.setattr(
        app_module,
        "load_production_model",
        lambda: (
            None,
            None,
        ),
    )


    monkeypatch.setattr(
        app_module,
        "store_prediction_event",
        lambda **kwargs: None,
    )


    with TestClient(
        app_module.app
    ) as client:

        app_module.app.state.model_ready = (
            False
        )


        response = client.post(
            "/predict",
            json=valid_customer,
        )


        assert response.status_code == 503