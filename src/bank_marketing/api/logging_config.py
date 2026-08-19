# src/bank_marketing/api/logging_config.py

import json
import logging
from datetime import datetime, timezone

from bank_marketing.config.settings import (
    settings,
)


# ---------------------------------------------------------
# APPLICATION LOGGER
# ---------------------------------------------------------

logger = logging.getLogger(
    "bank_marketing_api"
)

logger.setLevel(
    settings.log_level.upper()
)


# Prevent duplicate log handlers when Uvicorn reloads.
if not logger.handlers:

    handler = logging.StreamHandler()

    # We are already creating JSON ourselves,
    # so only print the message.
    formatter = logging.Formatter(
        "%(message)s"
    )

    handler.setFormatter(
        formatter
    )

    logger.addHandler(
        handler
    )


# Do not send the same log message again
# through the root logger.
logger.propagate = False


# ---------------------------------------------------------
# STRUCTURED JSON LOG FUNCTION
# ---------------------------------------------------------

def log_event(
    event: str,
    **fields,
) -> None:
    """
    Write one structured JSON log event.
    """

    log_record = {
        "timestamp":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "event":
            event,

        **fields,
    }


    logger.info(
        json.dumps(
            log_record,
            default=str,
        )
    )