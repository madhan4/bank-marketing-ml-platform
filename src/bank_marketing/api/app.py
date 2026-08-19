# src/bank_marketing/api/app.py

from contextlib import asynccontextmanager

import time
import uuid

import pandas as pd

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
)

from fastapi.exceptions import (
    RequestValidationError,
)

from fastapi.responses import (
    JSONResponse,
)


from bank_marketing.api.database import (
    init_db,
    store_prediction_event,
    update_prediction_latency,
    update_prediction_outcome,
)

from bank_marketing.api.logging_config import (
    log_event,
)

from bank_marketing.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

from bank_marketing.inference.predict import (
    MODEL_ALIAS,
    REGISTERED_MODEL_NAME,
    SELECTED_THRESHOLD,
    PredictionError,
    load_production_model,
)


# =========================================================
# APPLICATION LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(
    app: FastAPI,
):

    log_event(
        "application_starting",
        status="starting",
    )


    # -----------------------------------------------------
    # 1. INITIALIZE DATABASE
    # -----------------------------------------------------

    try:

        init_db()

        log_event(
            "database_initialized",
            status="success",
        )


    except Exception as error:

        log_event(
            "database_initialization_failed",
            status="error",
            error_type=
                type(error).__name__,
        )

        raise


    # -----------------------------------------------------
    # 2. LOAD PRODUCTION MODEL
    # -----------------------------------------------------

    try:

        (
            model,
            model_version,
        ) = load_production_model()


        app.state.model = model

        app.state.model_version = (
            model_version
        )

        app.state.model_ready = True


        log_event(
            "model_loaded",
            status="success",
            model_name=
                REGISTERED_MODEL_NAME,
            model_alias=
                MODEL_ALIAS,
            model_version=
                str(model_version),
        )


    except PredictionError as error:

        app.state.model = None

        app.state.model_version = None

        app.state.model_ready = False


        log_event(
            "model_load_failed",
            status="error",
            error_type=
                type(error).__name__,
            error=
                str(error),
        )


    # -----------------------------------------------------
    # FastAPI serves requests while execution pauses here.
    # -----------------------------------------------------

    yield


    # -----------------------------------------------------
    # APPLICATION SHUTDOWN
    # -----------------------------------------------------

    log_event(
        "application_shutting_down",
        status="stopping",
    )


    app.state.model = None

    app.state.model_version = None

    app.state.model_ready = False


# =========================================================
# CREATE FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title=(
        "Bank Marketing Prediction API"
    ),

    description=(
        "API for predicting whether "
        "a customer will subscribe "
        "to a term deposit."
    ),

    version="1.0.0",

    lifespan=lifespan,
)


# =========================================================
# REQUEST LOGGING MIDDLEWARE
# =========================================================

@app.middleware("http")
async def request_logging_middleware(
    request: Request,
    call_next,
):

    # -----------------------------------------------------
    # 1. Generate a unique request ID
    # -----------------------------------------------------

    request_id = str(
        uuid.uuid4()
    )


    # Store it on this request so endpoints and
    # exception handlers can access the same ID.
    request.state.request_id = (
        request_id
    )


    # -----------------------------------------------------
    # Store prediction IDs created during this request.
    #
    # /predict:
    #
    # [
    #     prediction_id
    # ]
    #
    # /predict/batch:
    #
    # [
    #     prediction_id_1,
    #     prediction_id_2,
    #     prediction_id_3,
    # ]
    #
    # -----------------------------------------------------

    request.state.prediction_ids = []


    # -----------------------------------------------------
    # 2. Start request timer
    # -----------------------------------------------------

    request_start = (
        time.perf_counter()
    )


    # -----------------------------------------------------
    # 3. Log incoming request
    # -----------------------------------------------------

    log_event(
        "request_started",

        request_id=
            request_id,

        method=
            request.method,

        path=
            request.url.path,

        status=
            "started",
    )


    try:

        # Send the request further into FastAPI.
        response = await call_next(
            request
        )


        # -------------------------------------------------
        # 4. Calculate total request latency
        # -------------------------------------------------

        latency_ms = (
            time.perf_counter()
            - request_start
        ) * 1000


        # -------------------------------------------------
        # 5. Store total request latency
        #
        # Every prediction created during this request
        # receives the same total HTTP request latency.
        # -------------------------------------------------

        update_prediction_latency(
            prediction_ids=
                request.state.prediction_ids,

            request_latency_ms=
                latency_ms,
        )


        # -------------------------------------------------
        # 6. Add request ID to HTTP response
        # -------------------------------------------------

        response.headers[
            "X-Request-ID"
        ] = request_id


        # -------------------------------------------------
        # 7. Log completed request
        # -------------------------------------------------

        log_event(
            "request_completed",

            request_id=
                request_id,

            method=
                request.method,

            path=
                request.url.path,

            response_status=
                response.status_code,

            latency_ms=
                round(
                    latency_ms,
                    3,
                ),

            status=(
                "success"
                if response.status_code < 400
                else "error"
            ),
        )


        return response


    except Exception as error:

        latency_ms = (
            time.perf_counter()
            - request_start
        ) * 1000


        log_event(
            "request_failed",

            request_id=
                request_id,

            method=
                request.method,

            path=
                request.url.path,

            latency_ms=
                round(
                    latency_ms,
                    3,
                ),

            error_type=
                type(error).__name__,

            status=
                "error",
        )


        raise


# =========================================================
# CENTRALIZED EXCEPTION HANDLER:
# PYDANTIC / REQUEST VALIDATION
# =========================================================

@app.exception_handler(
    RequestValidationError
)
async def validation_exception_handler(
    request: Request,
    error: RequestValidationError,
):

    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )


    # We log what type of validation failed,
    # but we do NOT log the customer's request body.

    log_event(
        "validation_failed",

        request_id=
            request_id,

        path=
            request.url.path,

        error_type=
            "RequestValidationError",

        validation_errors=
            error.errors(),

        status=
            "error",
    )


    return JSONResponse(
        status_code=422,

        content={
            "status":
                "error",

            "error":
                "validation_error",

            "detail":
                "Request validation failed.",

            "request_id":
                request_id,
        },
    )


# =========================================================
# CENTRALIZED EXCEPTION HANDLER:
# PREDICTION ERRORS
# =========================================================

@app.exception_handler(
    PredictionError
)
async def prediction_exception_handler(
    request: Request,
    error: PredictionError,
):

    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )


    log_event(
        "prediction_failed",

        request_id=
            request_id,

        model_version=
            getattr(
                request.app.state,
                "model_version",
                None,
            ),

        error_type=
            type(error).__name__,

        status=
            "error",
    )


    return JSONResponse(
        status_code=503,

        content={
            "status":
                "error",

            "error":
                "prediction_error",

            "detail":
                str(error),

            "request_id":
                request_id,
        },
    )


# =========================================================
# CENTRALIZED EXCEPTION HANDLER:
# HTTP ERRORS
# =========================================================

@app.exception_handler(
    HTTPException
)
async def http_exception_handler(
    request: Request,
    error: HTTPException,
):

    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )


    log_event(
        "http_error",

        request_id=
            request_id,

        path=
            request.url.path,

        response_status=
            error.status_code,

        status=
            "error",
    )


    return JSONResponse(
        status_code=
            error.status_code,

        content={
            "status":
                "error",

            "error":
                "http_error",

            "detail":
                str(error.detail),

            "request_id":
                request_id,
        },
    )


# =========================================================
# CENTRALIZED EXCEPTION HANDLER:
# UNEXPECTED SERVER ERRORS
# =========================================================

@app.exception_handler(
    Exception
)
async def unexpected_exception_handler(
    request: Request,
    error: Exception,
):

    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )


    # Do not expose internal exception details
    # to the API client.

    log_event(
        "unexpected_error",

        request_id=
            request_id,

        path=
            request.url.path,

        error_type=
            type(error).__name__,

        status=
            "error",
    )


    return JSONResponse(
        status_code=500,

        content={
            "status":
                "error",

            "error":
                "internal_server_error",

            "detail":
                "An unexpected server error occurred.",

            "request_id":
                request_id,
        },
    )


# =========================================================
# SHARED PREDICTION LOGIC
# =========================================================

def make_prediction(
    prediction_request:
        PredictionRequest,

    request:
        Request,
) -> dict:

    # -----------------------------------------------------
    # 1. Check model readiness
    # -----------------------------------------------------

    if not request.app.state.model_ready:

        raise PredictionError(
            "Production model is not ready."
        )


    model = (
        request.app.state.model
    )


    model_version = str(
        request.app.state.model_version
    )


    # -----------------------------------------------------
    # 2. Convert validated Pydantic request
    #    into dictionary
    # -----------------------------------------------------

    customer_data = (
        prediction_request.model_dump()
    )


    # -----------------------------------------------------
    # 3. Convert dictionary into DataFrame
    # -----------------------------------------------------

    customer_df = pd.DataFrame(
        [
            customer_data
        ]
    )


    # -----------------------------------------------------
    # 4. Find "yes" probability column
    # -----------------------------------------------------

    class_labels = (
        model.classes_
    )


    yes_class_index = (
        list(
            class_labels
        ).index(
            "yes"
        )
    )


    # -----------------------------------------------------
    # 5. Start prediction timer
    # -----------------------------------------------------

    prediction_start = (
        time.perf_counter()
    )


    # -----------------------------------------------------
    # 6. Generate probabilities
    # -----------------------------------------------------

    probabilities = (
        model.predict_proba(
            customer_df
        )
    )


    # -----------------------------------------------------
    # 7. Stop prediction timer
    # -----------------------------------------------------

    prediction_latency_ms = (
        time.perf_counter()
        - prediction_start
    ) * 1000


    # -----------------------------------------------------
    # 8. Extract subscription probability
    # -----------------------------------------------------

    subscription_probability = float(
        probabilities[
            0,
            yes_class_index,
        ]
    )


    # -----------------------------------------------------
    # 9. Apply selected threshold
    # -----------------------------------------------------

    prediction = int(
        subscription_probability
        >= SELECTED_THRESHOLD
    )


    # -----------------------------------------------------
    # 10. Generate unique prediction ID
    # -----------------------------------------------------

    prediction_id = str(
        uuid.uuid4()
    )


    # -----------------------------------------------------
    # 11. Store prediction event in PostgreSQL
    # -----------------------------------------------------

    store_prediction_event(
        prediction_id=
            prediction_id,

        model_version=
            model_version,

        approved_input_features=
            customer_data,

        prediction=
            prediction,

        probability=
            subscription_probability,

        threshold=
            SELECTED_THRESHOLD,
    )


    # -----------------------------------------------------
    # 12. Tell middleware which prediction belongs
    #     to this HTTP request.
    # -----------------------------------------------------

    request.state.prediction_ids.append(
        prediction_id
    )


    # -----------------------------------------------------
    # 13. STRUCTURED LOG
    # -----------------------------------------------------

    log_event(
        "prediction_completed",

        request_id=
            request.state.request_id,

        prediction_id=
            prediction_id,

        model_version=
            model_version,

        prediction_latency_ms=
            round(
                prediction_latency_ms,
                3,
            ),

        prediction=
            prediction,

        status=
            "success",
    )


    # -----------------------------------------------------
    # IMPORTANT:
    #
    # We DO NOT log:
    #
    # age
    # job
    # balance
    # housing
    # loan
    # marital status
    # etc.
    #
    # Approved features are persisted in PostgreSQL,
    # but are not written into structured application logs.
    # -----------------------------------------------------


    # -----------------------------------------------------
    # 14. Return prediction result
    # -----------------------------------------------------

    return {
        "prediction_id":
            prediction_id,

        "prediction":
            prediction,

        "subscription_probability":
            subscription_probability,

        "model_version":
            model_version,

        "threshold":
            SELECTED_THRESHOLD,
    }


# =========================================================
# ROOT
# =========================================================

@app.get("/")
def root():

    return {
        "service":
            "Bank Marketing Prediction API",

        "status":
            "running",

        "docs":
            "/docs",
    }


# =========================================================
# LIVENESS
# =========================================================

@app.get(
    "/health/live",
    response_model=HealthResponse,
)
def health_live():

    return {
        "status":
            "alive"
    }


# =========================================================
# READINESS
# =========================================================

@app.get(
    "/health/ready",
    response_model=HealthResponse,
)
def health_ready(
    request: Request,
):

    if not request.app.state.model_ready:

        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not ready."
            ),
        )


    return {
        "status":
            "ready"
    }


# =========================================================
# MODEL INFO
# =========================================================

@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
)
def model_info(
    request: Request,
):

    if not request.app.state.model_ready:

        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not ready."
            ),
        )


    return {
        "model_name":
            REGISTERED_MODEL_NAME,

        "model_alias":
            MODEL_ALIAS,

        "model_version":
            str(
                request.app.state.model_version
            ),

        "threshold":
            SELECTED_THRESHOLD,
    }


# =========================================================
# SINGLE PREDICTION
# =========================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {
            "model":
                ErrorResponse
        },

        503: {
            "model":
                ErrorResponse
        },

        500: {
            "model":
                ErrorResponse
        },
    },
)
def predict(
    prediction_request:
        PredictionRequest,

    request:
        Request,
):

    return make_prediction(
        prediction_request,
        request,
    )


# =========================================================
# BATCH PREDICTION
# =========================================================

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(
    prediction_request:
        BatchPredictionRequest,

    request:
        Request,
):

    predictions = []


    for customer in (
        prediction_request.customers
    ):

        result = make_prediction(
            customer,
            request,
        )

        predictions.append(
            result
        )


    return {
        "predictions":
            predictions
    }


# =========================================================
# FEEDBACK
# =========================================================

@app.post(
    "/feedback",
    response_model=FeedbackResponse,
)
def feedback(
    feedback_request:
        FeedbackRequest,
):

    updated = (
        update_prediction_outcome(
            prediction_id=
                feedback_request.prediction_id,

            actual_outcome=
                feedback_request.actual_outcome,
        )
    )


    if not updated:

        raise HTTPException(
            status_code=404,
            detail=(
                "Prediction ID was not found."
            ),
        )


    log_event(
        "feedback_received",

        prediction_id=
            feedback_request.prediction_id,

        actual_outcome=
            feedback_request.actual_outcome,

        status=
            "success",
    )


    return {
        "status":
            "received",

        "prediction_id":
            feedback_request.prediction_id,

        "actual_outcome":
            feedback_request.actual_outcome,
    }