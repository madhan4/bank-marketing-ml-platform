# src/bank_marketing/api/database.py

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    select,
)

from sqlalchemy.dialects.postgresql import JSONB

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)

from bank_marketing.config.settings import (
    settings,
)


# ---------------------------------------------------------
# DATABASE ENGINE
# ---------------------------------------------------------

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
)


SessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False,
)


# ---------------------------------------------------------
# SQLALCHEMY BASE
# ---------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------
# PREDICTION EVENT TABLE
# ---------------------------------------------------------

class PredictionEvent(Base):

    __tablename__ = "prediction_events"

    prediction_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    model_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    approved_input_features: Mapped[
        dict[str, Any]
    ] = mapped_column(
        JSONB,
        nullable=False,
    )

    prediction: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    request_latency_ms: Mapped[
        float | None
    ] = mapped_column(
        Float,
        nullable=True,
    )

    actual_outcome: Mapped[
        str | None
    ] = mapped_column(
        String(10),
        nullable=True,
    )


# ---------------------------------------------------------
# CREATE TABLES
# ---------------------------------------------------------

def init_db() -> None:

    Base.metadata.create_all(
        bind=engine
    )


# ---------------------------------------------------------
# STORE ONE PREDICTION
# ---------------------------------------------------------

def store_prediction_event(
    prediction_id: str,
    model_version: str,
    approved_input_features: dict[str, Any],
    prediction: int,
    probability: float,
    threshold: float,
) -> None:

    event = PredictionEvent(
        prediction_id=
            prediction_id,

        timestamp=
            datetime.now(
                timezone.utc
            ),

        model_version=
            model_version,

        approved_input_features=
            approved_input_features,

        prediction=
            prediction,

        probability=
            probability,

        threshold=
            threshold,

        request_latency_ms=
            None,

        actual_outcome=
            None,
    )


    with SessionLocal() as session:

        session.add(
            event
        )

        session.commit()


# ---------------------------------------------------------
# UPDATE REQUEST LATENCY
# ---------------------------------------------------------

def update_prediction_latency(
    prediction_ids: list[str],
    request_latency_ms: float,
) -> None:

    if not prediction_ids:
        return


    with SessionLocal() as session:

        events = session.scalars(
            select(
                PredictionEvent
            ).where(
                PredictionEvent.prediction_id.in_(
                    prediction_ids
                )
            )
        ).all()


        for event in events:

            event.request_latency_ms = (
                request_latency_ms
            )


        session.commit()


# ---------------------------------------------------------
# STORE ACTUAL OUTCOME
# ---------------------------------------------------------

def update_prediction_outcome(
    prediction_id: str,
    actual_outcome: str,
) -> bool:

    with SessionLocal() as session:

        event = session.get(
            PredictionEvent,
            prediction_id,
        )


        if event is None:
            return False


        event.actual_outcome = (
            actual_outcome
        )


        session.commit()

        return True


# ---------------------------------------------------------
# FETCH PREDICTION EVENT
# ---------------------------------------------------------

def get_prediction_event(
    prediction_id: str,
) -> PredictionEvent | None:

    with SessionLocal() as session:

        return session.get(
            PredictionEvent,
            prediction_id,
        )