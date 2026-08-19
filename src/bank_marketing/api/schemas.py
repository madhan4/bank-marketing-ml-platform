# src/bank_marketing/api/schemas.py

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
)


# ---------------------------------------------------------
# ALLOWED CATEGORY VALUES
# ---------------------------------------------------------

JobType = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]


MaritalType = Literal[
    "divorced",
    "married",
    "single",
]


EducationType = Literal[
    "primary",
    "secondary",
    "tertiary",
    "unknown",
]


YesNoType = Literal[
    "yes",
    "no",
]


ContactType = Literal[
    "cellular",
    "telephone",
    "unknown",
]


MonthType = Literal[
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
]


PreviousOutcomeType = Literal[
    "failure",
    "other",
    "success",
    "unknown",
]


# ---------------------------------------------------------
# SINGLE PREDICTION REQUEST
# ---------------------------------------------------------

class PredictionRequest(BaseModel):

    age: int = Field(
        ge=18,
        le=100,
    )

    job: JobType

    marital: MaritalType

    education: EducationType

    default: YesNoType

    balance: int = Field(
        ge=-1000000,
        le=10000000,
    )

    housing: YesNoType

    loan: YesNoType

    contact: ContactType

    day: int = Field(
        ge=1,
        le=31,
    )

    month: MonthType

    campaign: int = Field(
        ge=1,
        le=100,
    )

    pdays: int = Field(
        ge=-1,
        le=10000,
    )

    previous: int = Field(
        ge=0,
        le=1000,
    )

    poutcome: PreviousOutcomeType


# ---------------------------------------------------------
# SINGLE PREDICTION RESPONSE
# ---------------------------------------------------------

class PredictionResponse(BaseModel):

    prediction_id: str

    prediction: Literal[
        0,
        1,
    ]

    subscription_probability: float = Field(
        ge=0.0,
        le=1.0,
    )

    model_version: str

    threshold: float = Field(
        ge=0.0,
        le=1.0,
    )


# ---------------------------------------------------------
# BATCH PREDICTION REQUEST
# ---------------------------------------------------------

class BatchPredictionRequest(BaseModel):

    customers: list[
        PredictionRequest
    ] = Field(
        min_length=1,
        max_length=1000,
    )


# ---------------------------------------------------------
# BATCH PREDICTION RESPONSE
# ---------------------------------------------------------

class BatchPredictionResponse(BaseModel):

    predictions: list[
        PredictionResponse
    ]


# ---------------------------------------------------------
# ERROR RESPONSE
# ---------------------------------------------------------

class ErrorResponse(BaseModel):

    error: str

    detail: str | None = None


# ---------------------------------------------------------
# HEALTH RESPONSE
# ---------------------------------------------------------

class HealthResponse(BaseModel):

    status: str


# ---------------------------------------------------------
# MODEL INFO RESPONSE
# ---------------------------------------------------------

class ModelInfoResponse(BaseModel):

    model_name: str

    model_alias: str

    model_version: str

    threshold: float


# ---------------------------------------------------------
# FEEDBACK REQUEST
# ---------------------------------------------------------

class FeedbackRequest(BaseModel):

    prediction_id: str

    actual_outcome: Literal[
        "yes",
        "no",
    ]


# ---------------------------------------------------------
# FEEDBACK RESPONSE
# ---------------------------------------------------------

class FeedbackResponse(BaseModel):

    status: str

    prediction_id: str

    actual_outcome: Literal[
        "yes",
        "no",
    ]