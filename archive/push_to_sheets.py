from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import gspread
from gspread.exceptions import APIError, WorksheetNotFound
from google.oauth2.service_account import Credentials

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def get_client(service_account_path: str | Path) -> gspread.Client:
    """Authenticate with Google Sheets using a service account JSON key."""
    path = Path(service_account_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Service account JSON not found: {path}")

    creds = Credentials.from_service_account_file(str(path), scopes=SCOPES)
    return gspread.authorize(creds)


def open_worksheet(
    client: gspread.Client,
    sheet_id_or_url: str,
    worksheet_name: str,
) -> gspread.Worksheet:
    """Open a Google Sheet by spreadsheet ID or URL and select a tab."""
    spreadsheet = (
        client.open_by_url(sheet_id_or_url)
        if sheet_id_or_url.startswith("http")
        else client.open_by_key(sheet_id_or_url)
    )
    try:
        return spreadsheet.worksheet(worksheet_name)
    except WorksheetNotFound as exc:
        available = [ws.title for ws in spreadsheet.worksheets()]
        raise WorksheetNotFound(
            f"Worksheet '{worksheet_name}' not found. Available tabs: {available}"
        ) from exc


def push_new_rows(
    worksheet: gspread.Worksheet,
    rows: Sequence[Sequence[object]],
    *,
    dedupe_key_col: int | None = None,
    value_input_option: str = "USER_ENTERED",
) -> int:
    """
    Append new rows to the bottom of a worksheet.

    If `dedupe_key_col` is provided (0-based index), rows whose key already
    exists in that column are skipped before pushing.
    """
    if not rows:
        return 0

    existing_keys: set[str] = set()
    if dedupe_key_col is not None:
        existing_values = worksheet.get_all_values()
        for row in existing_values[1:]:  # skip header row
            if len(row) > dedupe_key_col and row[dedupe_key_col].strip():
                existing_keys.add(row[dedupe_key_col].strip())

    rows_to_append: list[list[object]] = []
    for row in rows:
        row_list = list(row)
        if dedupe_key_col is not None and len(row_list) > dedupe_key_col:
            key = str(row_list[dedupe_key_col]).strip()
            if key in existing_keys:
                continue
            existing_keys.add(key)
        rows_to_append.append(row_list)

    if not rows_to_append:
        return 0

    worksheet.append_rows(
        values=rows_to_append,
        value_input_option=value_input_option,
        insert_data_option="INSERT_ROWS",
    )
    return len(rows_to_append)


def main() -> None:
    creds_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "service_account.json")
    sheet_ref = os.environ["GOOGLE_SHEET_ID"]  # or full sheet URL
    worksheet_name = os.getenv("GOOGLE_WORKSHEET_NAME", "Data")

    new_records: list[list[object]] = [
        ["2026-12-24T20:45:00Z", "RUN-001", "OK", 1.42],
        ["2026-12-24T20:46:00Z", "RUN-002", "OK", 1.18],
    ]

    try:
        client = get_client(creds_path)
        worksheet = open_worksheet(client, sheet_ref, worksheet_name)
        pushed = push_new_rows(
            worksheet,
            new_records,
            dedupe_key_col=1,
            value_input_option="USER_ENTERED",
        )
        print(f"Pushed {pushed} new row(s) to '{worksheet_name}'.")
    except APIError as exc:
        raise RuntimeError(f"Google Sheets API error: {exc}") from exc


if __name__ == "__main__":
    main()
