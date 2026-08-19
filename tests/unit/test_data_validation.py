from bank_marketing.api.database import (
    DATABASE_URL,
)


def test_database_configuration():

    assert DATABASE_URL.startswith(
        "postgresql+psycopg://"
    )