"""Ardook Grant Screener API (FastAPI). Every route except login and health needs the shared login.

Local run (from app/api):  uvicorn main:app --reload --port 8000
Environment: DATABASE_URL, APP_USERNAME, APP_PASSWORD, SESSION_SECRET; optional MODEL_URL, MODEL_KEY, MODEL_NAME.
"""

import io
import time

import auth
import config  # noqa: F401  (puts src/ on the import path)
import db
import export
import ingest
import screening
from config import DEFAULT_MODEL, MAX_GRANTS_PER_BATCH, STALE_MINUTES, env
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ardook_grants.backends import APIError

app = FastAPI(title="Ardook Grant Screener", docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(RuntimeError)
def runtime_error(_: Request, e: RuntimeError):
    return JSONResponse({"detail": str(e)}, status_code=500)


def require_login(request: Request) -> str:
    user = auth.read_token(request.cookies.get(auth.COOKIE))
    if not user:
        raise HTTPException(401, "Please sign in")
    return user


Login = Depends(require_login)


# ---------------------------------------------------------------- session

class Credentials(BaseModel):
    username: str
    password: str


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/login")
def login(body: Credentials, request: Request, response: Response):
    if not auth.check_credentials(body.username.strip(), body.password):
        time.sleep(0.6)  # slows down password guessing
        raise HTTPException(401, "Wrong username or password")
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(auth.COOKIE, auth.make_token(body.username.strip()), max_age=auth.LIFETIME, httponly=True,
                        secure=secure, samesite="lax", path="/")
    return {"user": body.username.strip()}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}


@app.get("/api/me")
def me(user: str = Login):
    return {"user": user}


# ---------------------------------------------------------------- model server

def load_server(conn) -> screening.ModelServer | None:
    url = db.get_setting(conn, "model_url") or env("MODEL_URL")
    if not url:
        return None
    return screening.ModelServer(url.rstrip("/"), db.get_setting(conn, "model_key") or env("MODEL_KEY") or "",
                                 db.get_setting(conn, "model_name") or env("MODEL_NAME", DEFAULT_MODEL))


_status_cache: dict = {"at": 0.0, "value": None, "url": None}


@app.get("/api/status")
def status(refresh: bool = False, _: str = Login):
    with db.connect() as conn:
        server = load_server(conn)
    if refresh or time.time() - _status_cache["at"] > 15 or _status_cache["url"] != (server and server.url):
        _status_cache.update(at=time.time(), value=screening.check_server(server), url=server and server.url)
    return {**_status_cache["value"], "model": server.model if server else DEFAULT_MODEL,
            "url": server.url if server else None}


class Settings(BaseModel):
    model_url: str | None = None
    model_key: str | None = None  # empty string clears it; omitted keeps it
    model_name: str | None = None


@app.get("/api/settings")
def get_settings(_: str = Login):
    with db.connect() as conn:
        server = load_server(conn)
    key = server.key if server else ""
    return {"model_url": server.url if server else "", "model_name": server.model if server else DEFAULT_MODEL,
            "has_key": bool(key), "key_hint": f"…{key[-4:]}" if len(key) >= 8 else ""}


@app.put("/api/settings")
def put_settings(body: Settings, _: str = Login):
    with db.connect() as conn:
        if body.model_url is not None:
            url = body.model_url.strip().rstrip("/")
            if url and not url.startswith(("http://", "https://")):
                raise HTTPException(400, "The server URL must start with http:// or https://")
            if url and not url.endswith("/v1"):
                url += "/v1"  # vLLM's OpenAI-compatible API lives under /v1
            db.set_setting(conn, "model_url", url or None)
        if body.model_key is not None:
            db.set_setting(conn, "model_key", body.model_key.strip() or None)
        if body.model_name is not None:
            db.set_setting(conn, "model_name", body.model_name.strip() or None)
    _status_cache["at"] = 0.0
    return get_settings()


# ---------------------------------------------------------------- profiles

@app.get("/api/profiles")
def profiles(_: str = Login):
    out = []
    with db.connect() as conn:
        counts = {r["profile"]: r["n"] for r in conn.execute(
            "SELECT profile, count(*) AS n FROM corrections GROUP BY profile").fetchall()}
    for name, meta in screening.PROFILES.items():
        p = screening.get_profile(name)
        out.append({"id": name, "label": meta["label"], "blurb": meta["blurb"],
                    "examples": len(p.base_examples), "corrections": counts.get(name, 0)})
    return out


# ---------------------------------------------------------------- upload and batches

@app.get("/api/template.csv")
def template(_: str = Login):
    return PlainTextResponse(ingest.template_csv(), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="grant-upload-template.csv"'})


@app.post("/api/parse")
async def parse(file: UploadFile = File(...), _: str = Login):
    content = await file.read()
    if len(content) > 4_000_000:
        raise HTTPException(413, "The file is larger than 4 MB")
    try:
        parsed = ingest.parse_upload(content, file.filename or "")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # unreadable spreadsheet
        raise HTTPException(400, f"Could not read the file: {e}")
    if len(parsed["grants"]) > MAX_GRANTS_PER_BATCH:
        raise HTTPException(400, f"The file has {len(parsed['grants'])} grants; split it into batches of "
                                 f"{MAX_GRANTS_PER_BATCH} or fewer")
    return parsed


class GrantIn(BaseModel):
    fields: dict[str, str]
    closed: bool = False


class BatchIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    profile: str
    filename: str | None = None
    grants: list[GrantIn] = Field(min_length=1, max_length=MAX_GRANTS_PER_BATCH)


@app.post("/api/batches")
def create_batch(body: BatchIn, _: str = Login):
    if body.profile not in screening.PROFILES:
        raise HTTPException(400, "Unknown profile")
    grants = []
    for g in body.grants:
        known = {c: g.fields.get(c, "") for c in ingest.TEMPLATE_COLUMNS}
        extras = {k: v for k, v in g.fields.items() if k not in ingest.TEMPLATE_COLUMNS}
        built = ingest.build_grant(known, extras)
        if built["program"]:
            grants.append({**built, "closed": g.closed})
    if not grants:
        raise HTTPException(400, "Every grant needs a name (Program)")
    with db.connect() as conn:
        batch = conn.execute("INSERT INTO batches (name, profile, filename) VALUES (%s, %s, %s) RETURNING id",
                             (body.name.strip(), body.profile, body.filename)).fetchone()
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO grants (batch_id, position, program, fields, text, text_hash, closed) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [(batch["id"], i, g["program"], db.json(g["fields"]), g["text"], screening.text_hash(g["text"]),
                  g["closed"]) for i, g in enumerate(grants)])
    return {"id": batch["id"]}


BATCH_SUMMARY = """
SELECT b.id, b.name, b.profile, b.filename, b.created_at,
       count(g.id) AS total,
       count(g.id) FILTER (WHERE g.status = 'done') AS done,
       count(g.id) FILTER (WHERE g.status = 'error') AS errors,
       count(g.id) FILTER (WHERE g.status = 'done' AND coalesce(c.fit, g.result->>'fit') = 'High') AS high,
       count(g.id) FILTER (WHERE g.status = 'done' AND coalesce(c.fit, g.result->>'fit') = 'Moderate') AS moderate,
       count(g.id) FILTER (WHERE g.status = 'done' AND coalesce(c.fit, g.result->>'fit') = 'Low') AS low
FROM batches b
LEFT JOIN grants g ON g.batch_id = b.id
LEFT JOIN corrections c ON c.profile = b.profile AND c.text_hash = g.text_hash
"""


@app.get("/api/batches")
def list_batches(_: str = Login):
    with db.connect() as conn:
        return conn.execute(BATCH_SUMMARY + " GROUP BY b.id ORDER BY b.created_at DESC").fetchall()


GRANT_ROWS = """
SELECT g.id, g.position, g.program, g.fields, g.closed, g.status, g.error, g.result, g.started_at, g.finished_at,
       c.fit AS staff_fit, c.note AS staff_note, c.created_at AS corrected_at
FROM grants g
JOIN batches b ON b.id = g.batch_id
LEFT JOIN corrections c ON c.profile = b.profile AND c.text_hash = g.text_hash
"""


def get_batch_rows(conn, batch_id: int) -> tuple[dict, list[dict]]:
    batch = conn.execute(BATCH_SUMMARY + " WHERE b.id = %s GROUP BY b.id", (batch_id,)).fetchone()
    if not batch:
        raise HTTPException(404, "Batch not found")
    rows = conn.execute(GRANT_ROWS + " WHERE g.batch_id = %s ORDER BY g.position", (batch_id,)).fetchall()
    return batch, rows


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: int, _: str = Login):
    with db.connect() as conn:
        batch, rows = get_batch_rows(conn, batch_id)
    return {**batch, "grants": rows}


class BatchRename(BaseModel):
    name: str = Field(min_length=1, max_length=200)


@app.patch("/api/batches/{batch_id}")
def rename_batch(batch_id: int, body: BatchRename, _: str = Login):
    with db.connect() as conn:
        conn.execute("UPDATE batches SET name = %s WHERE id = %s", (body.name.strip(), batch_id))
    return {"ok": True}


@app.delete("/api/batches/{batch_id}")
def delete_batch(batch_id: int, _: str = Login):
    with db.connect() as conn:
        conn.execute("DELETE FROM batches WHERE id = %s", (batch_id,))
    return {"ok": True}


# ---------------------------------------------------------------- screening

CLAIM = f"""
UPDATE grants SET status = 'running', started_at = now(), error = NULL
WHERE id = (
    SELECT id FROM grants
    WHERE batch_id = %s AND (status = 'pending'
          OR (status = 'running' AND started_at < now() - interval '{STALE_MINUTES} minutes'))
    ORDER BY position LIMIT 1 FOR UPDATE SKIP LOCKED)
RETURNING id, program, fields, text, closed
"""


def _save(conn, grant_id: int, result: dict) -> None:
    conn.execute("UPDATE grants SET status = 'done', result = %s, finished_at = now(), error = NULL WHERE id = %s",
                 (db.json(result), grant_id))


def _load_batch(conn, batch_id: int) -> dict:
    batch = conn.execute("SELECT id, profile FROM batches WHERE id = %s", (batch_id,)).fetchone()
    if not batch:
        raise HTTPException(404, "Batch not found")
    return batch


@app.post("/api/batches/{batch_id}/cached")
def screen_cached(batch_id: int, _: str = Login):
    """Finish every waiting grant whose answers are already known. Needs no model server; takes seconds."""
    with db.connect() as conn:
        batch = _load_batch(conn, batch_id)
        profile = screening.get_profile(batch["profile"])
        retriever = screening.retriever_for(conn, profile)
        waiting = conn.execute("SELECT id, program, fields, text, closed FROM grants WHERE batch_id = %s "
                               "AND status = 'pending' ORDER BY position", (batch_id,)).fetchall()
        done = 0
        for g in waiting:
            if screening.needs_model(conn, screening.plan(profile, retriever, g["text"])):
                continue
            _save(conn, g["id"], screening.screen(conn, profile, retriever, g, None))
            done += 1
        remaining = conn.execute("SELECT count(*) AS n FROM grants WHERE batch_id = %s AND status IN "
                                 "('pending', 'running')", (batch_id,)).fetchone()["n"]
    return {"screened": done, "remaining": remaining}


@app.post("/api/batches/{batch_id}/next")
def screen_next(batch_id: int, _: str = Login):
    """Claim the next waiting grant of the batch and screen it with the model server.

    Several of these run at once (the page keeps a few in flight); the claim is atomic, so no grant is
    screened twice. Returns {"done": true} when nothing is left. A model-server failure puts the grant back
    in the queue and answers 503, so the page can stop and say the server is down."""
    with db.connect() as conn:
        batch = _load_batch(conn, batch_id)
        grant = conn.execute(CLAIM, (batch_id,)).fetchone()
        if not grant:
            return {"done": True}
        try:
            profile = screening.get_profile(batch["profile"])
            retriever = screening.retriever_for(conn, profile)
            result = screening.screen(conn, profile, retriever, grant, load_server(conn))
        except APIError as e:
            conn.execute("UPDATE grants SET status = 'pending', started_at = NULL, error = %s WHERE id = %s",
                         (str(e), grant["id"]))
            _status_cache["at"] = 0.0
            raise HTTPException(503, f"Model server problem: {e}")
        except Exception as e:  # a bug or bad data: keep the batch going, show the error on this grant
            conn.execute("UPDATE grants SET status = 'error', finished_at = now(), error = %s WHERE id = %s",
                         (f"{type(e).__name__}: {e}"[:500], grant["id"]))
            return {"done": False, "grant_id": grant["id"], "status": "error"}
        _save(conn, grant["id"], result)
    return {"done": False, "grant_id": grant["id"], "status": "done"}


@app.post("/api/batches/{batch_id}/retry")
def retry_failed(batch_id: int, _: str = Login):
    with db.connect() as conn:
        n = conn.execute("UPDATE grants SET status = 'pending', error = NULL, started_at = NULL WHERE batch_id = %s "
                         "AND status = 'error'", (batch_id,)).rowcount
    return {"requeued": n}


@app.post("/api/grants/{grant_id}/rescreen")
def rescreen(grant_id: int, _: str = Login):
    with db.connect() as conn:
        conn.execute("UPDATE grants SET status = 'pending', result = NULL, error = NULL, started_at = NULL, "
                     "finished_at = NULL WHERE id = %s", (grant_id,))
    return {"ok": True}


# ---------------------------------------------------------------- staff corrections

class Correction(BaseModel):
    fit: str
    note: str = Field(default="", max_length=500)


@app.put("/api/grants/{grant_id}/correction")
def correct(grant_id: int, body: Correction, _: str = Login):
    if body.fit not in ("High", "Moderate", "Low"):
        raise HTTPException(400, "Fit must be High, Moderate or Low")
    with db.connect() as conn:
        g = conn.execute("SELECT g.id, g.program, g.text, g.text_hash, b.profile FROM grants g JOIN batches b "
                         "ON b.id = g.batch_id WHERE g.id = %s", (grant_id,)).fetchone()
        if not g:
            raise HTTPException(404, "Grant not found")
        conn.execute(
            "INSERT INTO corrections (grant_id, profile, program, text, text_hash, fit, note) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (profile, text_hash) DO UPDATE SET "
            "fit = EXCLUDED.fit, note = EXCLUDED.note, grant_id = EXCLUDED.grant_id, created_at = now()",
            (g["id"], g["profile"], g["program"], g["text"], g["text_hash"], body.fit, body.note.strip()))
    return {"ok": True}


@app.delete("/api/grants/{grant_id}/correction")
def uncorrect(grant_id: int, _: str = Login):
    with db.connect() as conn:
        conn.execute("DELETE FROM corrections c USING grants g, batches b WHERE g.id = %s AND b.id = g.batch_id "
                     "AND c.profile = b.profile AND c.text_hash = g.text_hash", (grant_id,))
    return {"ok": True}


@app.get("/api/corrections")
def list_corrections(_: str = Login):
    with db.connect() as conn:
        return conn.execute("SELECT id, profile, program, fit, note, created_at FROM corrections "
                            "ORDER BY created_at DESC").fetchall()


@app.delete("/api/corrections/{correction_id}")
def delete_correction(correction_id: int, _: str = Login):
    with db.connect() as conn:
        conn.execute("DELETE FROM corrections WHERE id = %s", (correction_id,))
    return {"ok": True}


# ---------------------------------------------------------------- export

@app.get("/api/batches/{batch_id}/export")
def export_batch(batch_id: int, format: str = "xlsx", _: str = Login):
    with db.connect() as conn:
        batch, rows = get_batch_rows(conn, batch_id)
    profile_label = screening.PROFILES.get(batch["profile"], {}).get("label", batch["profile"])
    name = export.filename(batch["name"])
    if format == "csv":
        data, media = export.to_csv(rows, profile_label), "text/csv"
        name += ".csv"
    else:
        data = export.to_xlsx(rows, profile_label, batch["name"])
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        name += ".xlsx"
    return StreamingResponse(io.BytesIO(data), media_type=media,
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})
