# src/bank_marketing/config/settings.py

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


# ---------------------------------------------------------
# PROJECT ROOT
# ---------------------------------------------------------

PROJECT_ROOT = (
    Path(__file__).resolve().parents[3]
)


ENV_FILE_PATH = (
    PROJECT_ROOT / ".env"
)


# ---------------------------------------------------------
# APPLICATION SETTINGS
# ---------------------------------------------------------

class Settings(BaseSettings):
    """
    Central configuration for the application.

    Values can come from:

    1. Real environment variables
    2. Local .env file
    3. Defaults defined below
    """

    # -----------------------------------------------------
    # APPLICATION
    # -----------------------------------------------------

    app_env: str = Field(
        default="development",
        validation_alias="APP_ENV",
    )

    log_level: str = Field(
        default="INFO",
        validation_alias="LOG_LEVEL",
    )


    # -----------------------------------------------------
    # MLFLOW
    # -----------------------------------------------------

    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000",
        validation_alias="MLFLOW_TRACKING_URI",
    )

    model_name: str = Field(
        default="bank-marketing-conversion-model",
        validation_alias="MODEL_NAME",
    )

    model_alias: str = Field(
        default="champion",
        validation_alias="MODEL_ALIAS",
    )


    # -----------------------------------------------------
    # MODEL DECISION CONFIGURATION
    # -----------------------------------------------------

    prediction_threshold: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        validation_alias="PREDICTION_THRESHOLD",
    )


    # -----------------------------------------------------
    # DATABASE
    # -----------------------------------------------------

    database_url: str = Field(
        default=(
            "postgresql+psycopg://"
            "bank_user:bank_password"
            "@localhost:5432/"
            "bank_marketing"
        ),
        validation_alias="DATABASE_URL",
    )


    # -----------------------------------------------------
    # AWS
    # -----------------------------------------------------

    aws_region: str = Field(
        default="us-west-2",
        validation_alias="AWS_REGION",
    )


    # -----------------------------------------------------
    # PYDANTIC SETTINGS CONFIGURATION
    # -----------------------------------------------------

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )


# ---------------------------------------------------------
# CACHED SETTINGS
# ---------------------------------------------------------

@lru_cache
def get_settings() -> Settings:
    """
    Create the Settings object once
    and reuse it.
    """

    return Settings()


settings = get_settings()