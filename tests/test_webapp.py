"""The grant screener web service (app/api): upload parsing, login tokens and export.

These parts need only pandas and openpyxl, so they run in CI. The routes and the database need fastapi and psycopg
(app/api/requirements.txt) and are checked against a real Postgres instead.
"""

import io
import sys
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "api"))

import auth
import export
import ingest

from ardook_grants.data import load_tracker

REPO = Path(__file__).resolve().parents[1]
TRACKER_CSV = REPO / "reproduce" / "bundle" / "data" / "real_grants.csv"


def test_tracker_upload_gives_the_same_model_input_as_the_pipeline():
    parsed = ingest.parse_upload(TRACKER_CSV.read_bytes(), "real_grants.csv")
    expected = {g["program"]: g["text"] for g in load_tracker(TRACKER_CSV)}
    got = {g["program"]: g["text"] for g in parsed["grants"]}
    assert got == expected  # same text, so answers cached during the evaluation apply
    assert "Fit" in parsed["ignored_columns"]


def test_staff_judgments_never_reach_the_model():
    content = b"Program,Fit,Why It Fits Ardook Data,Requirements\nA grant,Excellent,great fit,Open to women founders\n"
    grant = ingest.parse_upload(content, "list.csv")["grants"][0]
    assert "Excellent" not in grant["text"] and "great fit" not in grant["text"]
    assert grant["text"] == "Program: A grant\nCore Requirements: Open to women founders"


def test_columns_are_matched_by_name_and_extra_columns_are_kept():
    content = b"Grant Name;Award;Due Date;Eligibility;Region\nX Fund;$5,000;2027-01-01;Startups;Armenia\n"
    parsed = ingest.parse_upload(content, "list.csv")
    g = parsed["grants"][0]
    assert parsed["columns"] == {"Program": "Grant Name", "Amount / Benefit": "Award", "Deadline": "Due Date",
                                 "Core Requirements": "Eligibility"}
    assert g["fields"]["Region"] == "Armenia" and "Region: Armenia" in g["text"]


def test_excel_upload_prefers_the_grant_tracker_sheet():
    wb = Workbook()
    wb.active.title = "Summary"
    wb.active.append(["Count"])
    ws = wb.create_sheet("Grant Tracker")
    ws.append(["Program", "Core Requirements", "Current Status (as last reported)"])
    ws.append(["Open Grant", "Anyone", "Open"])
    ws.append(["Old Grant", "Anyone", "Closed for 2026"])
    ws.append([None, None, None])
    buffer = io.BytesIO()
    wb.save(buffer)
    grants = ingest.parse_upload(buffer.getvalue(), "tracker.xlsx")["grants"]
    assert [(g["program"], g["closed"]) for g in grants] == [("Open Grant", False), ("Old Grant", True)]


def test_upload_errors_are_explained():
    with pytest.raises(ValueError, match="csv, .xlsx"):
        ingest.parse_upload(b"%PDF-1.7", "x.pdf")
    with pytest.raises(ValueError, match="grant name column"):
        ingest.parse_upload(b"Amount,Deadline\n5,2027\n", "x.csv")


def test_login_token(monkeypatch):
    monkeypatch.setenv("APP_USERNAME", "staff")
    monkeypatch.setenv("APP_PASSWORD", "pw")
    monkeypatch.setenv("SESSION_SECRET", "s3cret")
    assert auth.check_credentials("staff", "pw")
    assert not auth.check_credentials("staff", "wrong")
    token = auth.make_token("staff")
    assert auth.read_token(token) == "staff"
    assert auth.read_token(token[:-2] + "xx") is None  # tampered
    monkeypatch.setenv("APP_PASSWORD", "changed")
    assert auth.read_token(token) is None  # a new password signs everyone out


def test_no_login_without_configured_credentials(monkeypatch):
    monkeypatch.delenv("APP_USERNAME", raising=False)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    assert not auth.check_credentials("", "")


def test_export_sorts_by_fit_and_prefers_staff_ratings():
    def row(program, fit, staff=None):
        return {"program": program, "fields": {"Official Source": "https://example.org"}, "status": "done",
                "error": None, "result": {"fit": fit, "eligibility": "Lead", "why": "w", "check": "", "notes": ""},
                "staff_fit": staff, "staff_note": "note" if staff else None}

    rows = [row("Low one", "Low"), row("Model said low", "Low", staff="High"), row("Moderate one", "Moderate")]
    records = export.records(rows, "Ardook Data")
    assert [r["Program"] for r in records] == ["Model said low", "Moderate one", "Low one"]
    ws = load_workbook(io.BytesIO(export.to_xlsx(rows, "Ardook Data", "t"))).active
    assert ws["A2"].value == "Model said low" and ws["E2"].value == "High"
