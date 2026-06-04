"""
Download the Telco Customer Churn dataset from IBM's GitHub repository.

Source: IBM Sample Datasets — Telco Customer Churn
URL: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
Records: 7,043 customers with 21 columns
Target: Churn (Yes/No)
"""

import os
import sys
from pathlib import Path

import requests


# Primary and fallback URLs for the dataset
DATASET_URLS: list[str] = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/main/data/Telco-Customer-Churn.csv",
]

# Output path
DATA_DIR: Path = Path(__file__).resolve().parent
OUTPUT_PATH: Path = DATA_DIR / "telco_churn.csv"


def download_dataset(output_path: Path = OUTPUT_PATH, force: bool = False) -> Path:
    """Download the Telco Customer Churn dataset.

    Args:
        output_path: Path where the CSV file will be saved.
        force: If True, re-download even if the file already exists.

    Returns:
        Path to the downloaded CSV file.

    Raises:
        RuntimeError: If the dataset cannot be downloaded from any URL.
    """
    if output_path.exists() and not force:
        print(f"✓ Dataset already exists at: {output_path}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    for url in DATASET_URLS:
        try:
            print(f"⏳ Downloading dataset from:\n  {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            output_path.write_text(response.text, encoding="utf-8")

            # Validate the download
            line_count = len(response.text.strip().split("\n"))
            print(f"✓ Downloaded successfully: {output_path}")
            print(f"  Records: {line_count - 1} (+ 1 header row)")

            if line_count < 7000:
                print(f"⚠ Warning: Expected ~7,043 records but got {line_count - 1}")

            return output_path

        except requests.RequestException as e:
            print(f"✗ Failed to download from {url}: {e}")
            continue

    raise RuntimeError(
        "Could not download the dataset from any URL. "
        "Please download manually from Kaggle: "
        "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
    )


if __name__ == "__main__":
    force_download = "--force" in sys.argv
    try:
        path = download_dataset(force=force_download)
        print(f"\n✓ Dataset ready at: {path}")
    except RuntimeError as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        sys.exit(1)
