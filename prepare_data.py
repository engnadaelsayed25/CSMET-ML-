import re
import tarfile
from pathlib import Path
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser

import pandas as pd


# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EXTRACT_DIR = DATA_DIR / "extracted"


# Dataset archives
DATASETS = {
    "20030228_easy_ham.tar.bz2": "ham",
    "20030228_spam.tar.bz2": "spam"
}


class HTMLTextParser(HTMLParser):
    """Extract readable text from HTML email content."""

    def __init__(self):
        super().__init__()
        self.text_parts = []

    def handle_data(self, data):
        self.text_parts.append(data)

    def get_text(self):
        return " ".join(self.text_parts)


def extract_dataset(archive_name, label):
    """Extract one dataset archive."""

    archive_path = DATA_DIR / archive_name
    output_dir = EXTRACT_DIR / label

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {archive_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nExtracting {archive_name}...")

    with tarfile.open(archive_path, "r:bz2") as archive:
        archive.extractall(
            path=output_dir,
            filter="data"
        )

    print(f"{label} dataset extracted successfully.")


def decode_part(part):
    """Decode an email text part safely."""

    payload = part.get_payload(decode=True)

    if payload is None:
        payload = part.get_payload()

        if isinstance(payload, str):
            return payload

        return ""

    charset = part.get_content_charset() or "utf-8"

    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def parse_email(file_path):
    """Read an email and extract its subject and body."""

    try:
        raw_email = file_path.read_bytes()

        message = BytesParser(
            policy=policy.default
        ).parsebytes(raw_email)

    except Exception:
        return ""

    subject = str(message.get("subject", ""))

    plain_parts = []
    html_parts = []

    if message.is_multipart():
        parts = message.walk()
    else:
        parts = [message]

    for part in parts:

        if part.get_content_maintype() == "multipart":
            continue

        if part.get_content_disposition() == "attachment":
            continue

        content_type = part.get_content_type()

        if content_type not in ("text/plain", "text/html"):
            continue

        content = decode_part(part)

        if content_type == "text/plain":
            plain_parts.append(content)

        else:
            parser = HTMLTextParser()
            parser.feed(content)
            html_parts.append(parser.get_text())

    # Prefer plain text when available.
    if plain_parts:
        body = " ".join(plain_parts)
    else:
        body = " ".join(html_parts)

    text = subject + " " + body

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def collect_emails(label):
    """Collect emails from an extracted dataset folder."""

    folder = EXTRACT_DIR / label

    records = []

    for file_path in folder.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.name.lower().startswith("readme"):
            continue

        text = parse_email(file_path)

        if not text:
            continue

        records.append({
            "text": text,
            "label": label
        })

    print(f"{label.upper()} messages: {len(records)}")

    return records


def main():

    print("Starting dataset preparation...")

    # Create required folders.
    DATA_DIR.mkdir(exist_ok=True)
    EXTRACT_DIR.mkdir(exist_ok=True)

    # Extract both datasets.
    for archive_name, label in DATASETS.items():
        extract_dataset(archive_name, label)

    # Read email messages.
    all_records = []

    for label in DATASETS.values():
        all_records.extend(
            collect_emails(label)
        )

    if not all_records:
        raise RuntimeError(
            "No emails were found. Please check the dataset files."
        )

    # Create a DataFrame.
    df = pd.DataFrame(all_records)

    # Save prepared dataset.
    output_file = DATA_DIR / "emails.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDataset preparation completed!")
    print("--------------------------------")
    print("Total messages:", len(df))
    print("\nMessages per class:")
    print(df["label"].value_counts())
    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()