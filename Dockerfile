# ---------------------------------------------------------
# BASE IMAGE
# ---------------------------------------------------------

FROM python:3.12-slim


# ---------------------------------------------------------
# PYTHON RUNTIME SETTINGS
# ---------------------------------------------------------

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src


# ---------------------------------------------------------
# APPLICATION DIRECTORY
# ---------------------------------------------------------

WORKDIR /app


# ---------------------------------------------------------
# CREATE NON-ROOT USER
# ---------------------------------------------------------

RUN addgroup --system appgroup \
    && adduser --system \
        --ingroup appgroup \
        appuser


# ---------------------------------------------------------
# INSTALL PYTHON DEPENDENCIES
# ---------------------------------------------------------

COPY requirements.txt /app/requirements.txt

RUN pip install \
    --no-cache-dir \
    -r requirements.txt


# ---------------------------------------------------------
# COPY APPLICATION CODE
# ---------------------------------------------------------

COPY src /app/src


# ---------------------------------------------------------
# FILE OWNERSHIP
# ---------------------------------------------------------

RUN chown -R \
    appuser:appgroup \
    /app


# ---------------------------------------------------------
# RUN AS NON-ROOT USER
# ---------------------------------------------------------

USER appuser


# ---------------------------------------------------------
# APPLICATION PORT
# ---------------------------------------------------------

EXPOSE 8000


# ---------------------------------------------------------
# CONTAINER HEALTH CHECK
# ---------------------------------------------------------

HEALTHCHECK \
    --interval=30s \
    --timeout=5s \
    --start-period=20s \
    --retries=3 \
    CMD python -c \
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready')" \
    || exit 1


# ---------------------------------------------------------
# START FASTAPI
# ---------------------------------------------------------

CMD ["uvicorn", "bank_marketing.api.app:app", "--host", "0.0.0.0", "--port", "8000"]