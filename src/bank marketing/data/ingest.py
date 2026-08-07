import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


# Official UCI Bank Marketing dataset download URL
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

# File we ultimately want to preserve
CSV_NAME = "bank-full.csv"


# Project root:
# src/bank_marketing/data/ingest.py
#                    ↑ data
#              ↑ bank_marketing
#          ↑ src
#      ↑ project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Raw-data paths
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_FILE_PATH = RAW_DATA_DIR / CSV_NAME
METADATA_PATH = RAW_DATA_DIR / "metadata.json"


def download_raw_data() -> Path:
    """
    Download the original UCI Bank Marketing dataset
    and preserve bank-full.csv inside data/raw/.
    """

    # If the raw file already exists, do not overwrite it.
    if RAW_FILE_PATH.exists():
        print(f"Raw dataset already exists: {RAW_FILE_PATH}")
        return RAW_FILE_PATH

    # Make sure data/raw exists.
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset from: {DATA_URL}")

    # Download the outer UCI ZIP archive.
    with urlopen(DATA_URL) as response:
        outer_zip_bytes = BytesIO(response.read())

    # Open the outer ZIP archive.
    with ZipFile(outer_zip_bytes) as outer_zip:

        # The actual Bank Marketing files are inside bank.zip.
        if "bank.zip" not in outer_zip.namelist():
            raise FileNotFoundError(
                "bank.zip was not found inside the downloaded UCI archive."
            )

        # Read the inner bank.zip into memory.
        bank_zip_bytes = BytesIO(
            outer_zip.read("bank.zip")
        )

    # Open the inner bank.zip archive.
    with ZipFile(bank_zip_bytes) as bank_zip:

        # bank-full.csv is directly inside bank.zip.
        if CSV_NAME not in bank_zip.namelist():
            raise FileNotFoundError(
                f"{CSV_NAME} was not found inside bank.zip."
            )

        # Read the original CSV bytes.
        csv_bytes = bank_zip.read(CSV_NAME)

    # Save the exact raw CSV bytes without modifying them.
    RAW_FILE_PATH.write_bytes(csv_bytes)

    print(f"Raw dataset saved to: {RAW_FILE_PATH}")

    return RAW_FILE_PATH


def verify_raw_file(file_path: Path) -> None:
    """
    Verify that the expected raw dataset exists.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {file_path}"
        )

    if file_path.stat().st_size == 0:
        raise ValueError(
            f"Raw dataset is empty: {file_path}"
        )


def calculate_sha256(file_path: Path) -> str:
    """
    Calculate the SHA-256 fingerprint of the raw dataset.
    """

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_raw_data(file_path: Path) -> pd.DataFrame:
    """
    Load the raw Bank Marketing CSV into pandas.
    """

    return pd.read_csv(
        file_path,
        sep=";"
    )


def create_metadata(
    df: pd.DataFrame,
    file_path: Path
) -> dict:
    """
    Create metadata describing the raw dataset.
    """

    metadata = {
        "source": "UCI Bank Marketing",
        "download_url": DATA_URL,
        "recorded_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "raw_file": file_path.name,
        "raw_rows": df.shape[0],
        "raw_columns": df.shape[1],
        "file_size_bytes": file_path.stat().st_size,
        "file_hash_sha256": calculate_sha256(file_path),
    }

    return metadata


def save_metadata(metadata: dict) -> None:
    """
    Save ingestion metadata as JSON.
    """

    with METADATA_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2
        )

    print(f"Metadata saved to: {METADATA_PATH}")


def main() -> None:
    """
    Run the complete raw-data ingestion process.
    """

    # Step 1: Download or locate the raw dataset.
    raw_file_path = download_raw_data()

    # Step 2: Verify that the raw file is valid enough to continue.
    verify_raw_file(raw_file_path)

    # Step 3: Load the raw CSV into pandas.
    df = load_raw_data(raw_file_path)

    # Step 4: Create metadata about the exact raw dataset.
    metadata = create_metadata(
        df,
        raw_file_path
    )

    # Step 5: Save the metadata.
    save_metadata(metadata)

    # Step 6: Print a quick ingestion summary.
    print("\nIngestion completed successfully.")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(
        f"SHA-256: "
        f"{metadata['file_hash_sha256']}"
    )


if __name__ == "__main__":
    main()