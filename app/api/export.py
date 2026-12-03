"""Batch results as Excel or CSV, in the Grant Tracker's column order so rows paste into Ardook's sheet."""

import csv
import io
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

FIT_ORDER = {"High": 0, "Moderate": 1, "Low": 2}
COLUMNS = [  # (header, width)
    ("Program", 38), ("Type", 14), ("Amount / Benefit", 20), ("Deadline", 14), ("Fit", 10), ("Eligibility", 16),
    ("Why", 60), ("Check before applying", 50), ("Notes", 30), ("Staff rating", 12), ("Staff note", 40),
    ("Core Requirements", 60), ("Official Source", 40), ("Screened for", 14),
]
FILLS = {"High": "D9F2E3", "Moderate": "FFF1CC", "Low": "F6DADA"}


def filename(name: str) -> str:
    return (re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "grants")[:60] + "-screened"


def records(rows: list[dict], profile_label: str) -> list[dict]:
    out = []
    for r in rows:
        f, res = r["fields"] or {}, r["result"] or {}
        model_fit = res.get("fit", "")
        out.append({
            "Program": r["program"], "Type": f.get("Type", ""), "Amount / Benefit": f.get("Amount / Benefit", ""),
            "Deadline": f.get("Deadline", ""),
            "Fit": r.get("staff_fit") or model_fit or {"error": "Error"}.get(r["status"], "Not screened"),
            "Eligibility": res.get("eligibility", ""), "Why": res.get("why", "") or (r.get("error") or ""),
            "Check before applying": res.get("check", ""), "Notes": res.get("notes", ""),
            "Staff rating": r.get("staff_fit") or "", "Staff note": r.get("staff_note") or "",
            "Core Requirements": f.get("Core Requirements", ""), "Official Source": f.get("Official Source", ""),
            "Screened for": profile_label,
        })
    return sorted(out, key=lambda x: (FIT_ORDER.get(x["Fit"], 3), x["Program"].lower()))


def to_csv(rows: list[dict], profile_label: str) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=[c for c, _ in COLUMNS])
    writer.writeheader()
    writer.writerows(records(rows, profile_label))
    return buffer.getvalue().encode("utf-8-sig")  # BOM: Excel opens it as UTF-8


def to_xlsx(rows: list[dict], profile_label: str, title: str) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Screened grants"
    ws.append([c for c, _ in COLUMNS])
    for i, (_, width) in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
        cell = ws.cell(row=1, column=i)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F3A34")
    fit_col = [c for c, _ in COLUMNS].index("Fit") + 1
    for rec in records(rows, profile_label):
        ws.append([rec[c] for c, _ in COLUMNS])
        row = ws.max_row
        for col in range(1, len(COLUMNS) + 1):
            ws.cell(row=row, column=col).alignment = Alignment(wrap_text=True, vertical="top")
        if rec["Fit"] in FILLS:
            ws.cell(row=row, column=fit_col).fill = PatternFill("solid", fgColor=FILLS[rec["Fit"]])
        source = rec["Official Source"]
        if source.startswith(("http://", "https://")):
            ws.cell(row=row, column=len(COLUMNS) - 1).hyperlink = source
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    wb.properties.title = title
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
