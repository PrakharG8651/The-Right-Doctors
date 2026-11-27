import json
import logging
import time
import requests
from requests.exceptions import (
    ConnectionError,
    ConnectTimeout,
    HTTPError,
    ReadTimeout,
    RequestException,
)

API_URL = "http://192.168.1.100:8000/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"

# (connect timeout, read timeout) in seconds
TIMEOUT = (5, 30)
MAX_RETRIES = 3
BACKOFF_BASE = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

RAW_DATA = """
[
  {
    "id": "PMID:349281",
    "ArticleTitle": "Efficacy of Drug X in severe cardiac failure.",
    "abstract_text": "We tested 500 patients. The drug worked in 40% of cases but caused nausea.",
    "authorList": ["Smith, J", "Doe, A"]
  },
  {
    "id": 8829102,
    "title": null,
    "Abstract": "Null hypothesis rejected. No significant improvement noted in cohort B vs placebo.",
    "authors": "Unknown"
  },
  {
    "id": "ERR_NOT_FOUND",
    "ArticleTitle": "Corrupted Entry",
    "abstract_text": null
  }
]
"""


def clean_record(entry):
    """Standardizes a single PubMed entry, or returns None if it's unusable."""
    if not isinstance(entry, dict):
        return None

    raw_id = entry.get("id")
    record_id = str(raw_id).strip() if raw_id is not None else ""
    if not record_id or record_id.upper().startswith("ERR_"):
        logger.warning("Skipping corrupted record with ID: %s", record_id or "MISSING")
        return None

    abstract = entry.get("abstract_text") or entry.get("Abstract")
    if not isinstance(abstract, str) or not abstract.strip():
        logger.warning("Skipping ID %s: missing or null abstract.", record_id)
        return None

    title = entry.get("ArticleTitle") or entry.get("title")
    title = title.strip() if isinstance(title, str) and title.strip() else "Untitled Study"

    raw_authors = entry.get("authorList") or entry.get("authors")
    if isinstance(raw_authors, list):
        authors = [str(a).strip() for a in raw_authors if a] or ["Unknown"]
    elif isinstance(raw_authors, str) and raw_authors.strip():
        authors = [raw_authors.strip()]
    else:
        authors = ["Unknown"]

    return {
        "id": record_id,
        "title": title,
        "abstract": abstract.strip(),
        "authors": authors,
    }


def load_valid_records(raw_json):
    """Parses the raw JSON string and returns only clean, valid records."""
    try:
        records = json.loads(raw_json)
    except json.JSONDecodeError as err:
        logger.error("Invalid JSON input: %s", err)
        return []

    if not isinstance(records, list):
        logger.error("Expected a JSON list of records.")
        return []

    valid_records = []
    for item in records:
        cleaned = clean_record(item)
        if cleaned:
            valid_records.append(cleaned)

    logger.info("Cleaned data: %d/%d records ready.", len(valid_records), len(records))
    return valid_records


def create_payload(record):
    """Builds an OpenAI-compatible chat request for the local vLLM server."""
    return {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a clinical research assistant. "
                    "Summarize the clinical outcome of this study in one sentence."
                ),
            },
            {
                "role": "user",
                "content": f"Title: {record['title']}\nAbstract: {record['abstract']}",
            },
        ],
        "temperature": 0.1,
        "max_tokens": 100,
    }


def fetch_summary(session, record):
    """Sends a study to the local LLM with timeout and retry handling."""
    payload = create_payload(record)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info("Sending ID %s (attempt %d/%d)...", record["id"], attempt, MAX_RETRIES)
            response = session.post(API_URL, json=payload, timeout=TIMEOUT)
            response.raise_for_status()

            data = response.json()
            content = data["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                logger.warning("Empty summary returned for ID %s.", record["id"])
                return None
            return content.strip()

        except ConnectTimeout:
            logger.warning(
                "Connection timed out for ID %s after %ds (attempt %d/%d).",
                record["id"], TIMEOUT[0], attempt, MAX_RETRIES,
            )
        except ReadTimeout:
            logger.warning(
                "Server took longer than %ds to respond for ID %s (attempt %d/%d).",
                TIMEOUT[1], record["id"], attempt, MAX_RETRIES,
            )
        except ConnectionError:
            logger.warning(
                "Could not connect to %s for ID %s (attempt %d/%d).",
                API_URL, record["id"], attempt, MAX_RETRIES,
            )
        except HTTPError as err:
            status = err.response.status_code if err.response is not None else None
            logger.error("HTTP %s error for ID %s: %s", status or "unknown", record["id"], err)
            # Don't retry permanent 4xx client errors (except 408 timeout and 429 rate limit)
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                return None
        except (KeyError, IndexError, ValueError, TypeError) as err:
            logger.error("Unexpected response format for ID %s: %s", record["id"], err)
            return None
        except RequestException as err:
            logger.error("Network error for ID %s: %s", record["id"], err)

        if attempt < MAX_RETRIES:
            wait_time = BACKOFF_BASE ** attempt
            logger.info("Retrying in %ds...", wait_time)
            time.sleep(wait_time)

    logger.error("Giving up on ID %s after %d attempts.", record["id"], MAX_RETRIES)
    return None


def main():
    records = load_valid_records(RAW_DATA)
    if not records:
        logger.warning("No valid records found. Exiting.")
        return

    results = []
    with requests.Session() as session:
        session.headers.update({"Content-Type": "application/json"})

        for record in records:
            summary = fetch_summary(session, record)
            results.append({
                "id": record["id"],
                "title": record["title"],
                "authors": record["authors"],
                "clinical_summary": summary or "FAILED_TO_SUMMARIZE",
            })

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()