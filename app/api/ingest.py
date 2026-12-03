"""Read an uploaded grant list (CSV or Excel) into grants the pipeline can screen.

Columns are matched by name, so Ardook's Grant Tracker, its Google Sheets export and simpler lists all work.
The grant text is built exactly like ardook_grants.data.load_tracker does (same fields, same order), so a grant
from our evaluation gets the same model input, and cached answers apply. Columns that hold staff judgments
(Fit, Why It Fits, Key Concern, ...) never go into the model input.
"""

import csv
import io
import re

import config  # noqa: F401  (puts src/ on the import path)
import pandas as pd

from ardook_grants.data import INPUT_COLUMNS, _clean, grant_text

# Canonical column -> accepted header names (compared lowercase, punctuation-insensitive).
ALIASES = {
    "Program": ["program", "program name", "grant", "grant name", "name", "title", "opportunity", "grant title"],
    "Type": ["type", "category", "grant type", "kind"],
    "Amount / Benefit": ["amount / benefit", "amount", "benefit", "award", "award amount", "funding", "funding amount",
                         "prize", "value"],
    "Deadline": ["deadline", "due date", "close date", "closing date", "application deadline", "due"],
    "Core Requirements": ["core requirements", "requirements", "eligibility", "eligibility requirements",
                          "description", "summary", "details", "about", "criteria"],
    "Official Source": ["official source", "url", "link", "website", "source", "official link", "apply link"],
}
# Staff judgments and bookkeeping: shown nowhere to the model (they would leak the answer).
IGNORED = ["fit", "why it fits", "key concern", "recommended action", "current status", "status", "applied",
           "priority / deadline order", "priority", "grant id", "id", "notes", "how synthetic"]
TEMPLATE_COLUMNS = ["Program", "Type", "Amount / Benefit", "Deadline", "Core Requirements", "Official Source"]


def _key(header: str) -> str:
    return re.sub(r"[^a-z0-9/ ]+", "", str(header).lower()).strip()


def _read(content: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None, engine="openpyxl", dtype=str)
        sheet = next((s for s in sheets if s.strip().lower() == "grant tracker"), next(iter(sheets)))
        return sheets[sheet].fillna("")
    if name.endswith((".csv", ".txt")):
        text = content.decode("utf-8-sig", errors="replace")
        try:
            dialect = csv.Sniffer().sniff(text[:5000], delimiters=",;\t")
            sep = dialect.delimiter
        except csv.Error:
            sep = ","
        return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, sep=sep)
    raise ValueError("Upload a .csv, .xlsx or .xlsm file")


def map_columns(columns: list[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """(canonical -> header, extra headers kept as grant text, ignored headers)."""
    mapping, extras, ignored = {}, [], []
    for header in columns:
        k = _key(header)
        if not k or k.startswith("unnamed"):
            continue
        canonical = next((c for c, names in ALIASES.items() if k in names and c not in mapping), None)
        if canonical:
            mapping[canonical] = header
        elif any(k == i or k.startswith(i) for i in IGNORED):
            ignored.append(header)
        else:
            extras.append(header)
    return mapping, extras, ignored


def build_grant(values: dict[str, str], extras: dict[str, str] | None = None) -> dict:
    """One grant from canonical fields (and extra named fields), as stored and screened."""
    fields = {c: _clean(values.get(c, "")) for c in TEMPLATE_COLUMNS}
    extras = {k: _clean(v) for k, v in (extras or {}).items() if _clean(v)}
    text_fields = {c: fields[c] for c in INPUT_COLUMNS if fields[c]}
    text_fields.update(extras)
    return {"program": fields["Program"], "fields": {**fields, **extras}, "text": grant_text(text_fields)}


def parse_upload(content: bytes, filename: str) -> dict:
    df = _read(content, filename)
    mapping, extras, ignored = map_columns(list(df.columns))
    warnings = []
    if "Program" not in mapping:
        raise ValueError(f"No grant name column found. Name one column 'Program' (found: {', '.join(map(str, df.columns))})")
    if "Core Requirements" not in mapping and not extras:
        warnings.append("No requirements or description column: screening works best with the grant's eligibility text.")
    status_col = next((c for c in df.columns if _key(c).startswith("current status") or _key(c) == "status"), None)

    grants, seen = [], set()
    for _, row in df.iterrows():
        values = {c: row[h] for c, h in mapping.items()}
        g = build_grant(values, {h: row[h] for h in extras})
        if not g["program"]:
            continue  # blank or separator rows ("DATA ADDED")
        g["closed"] = bool(status_col) and _clean(row[status_col]).lower().startswith("closed")
        if g["text"] in seen:
            warnings.append(f"Skipped a duplicate of \"{g['program']}\".")
            continue
        seen.add(g["text"])
        grants.append(g)
    if not grants:
        raise ValueError("No grants found in the file")
    return {"grants": grants, "columns": {c: str(h) for c, h in mapping.items()}, "extra_columns": [str(e) for e in extras],
            "ignored_columns": [str(i) for i in ignored], "warnings": warnings}


def template_csv() -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(TEMPLATE_COLUMNS)
    writer.writerow(["Example Women Founders Grant", "Grant", "$10,000", "2027-03-31",
                     "Open to women-led for-profit startups worldwide; under 5 years old; pitch deck required.",
                     "https://example.org/grant"])
    return out.getvalue()
