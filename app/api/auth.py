"""One shared login for Ardook staff. The username and password live only in environment variables
(APP_USERNAME, APP_PASSWORD), never in the repository. A signed cookie keeps people signed in."""

import base64
import hashlib
import hmac
import time

from config import env

COOKIE = "ardook_session"
LIFETIME = 30 * 24 * 3600  # 30 days


def _secret() -> bytes:
    secret = env("SESSION_SECRET")
    if not secret:
        raise RuntimeError("SESSION_SECRET is not set")
    return secret.encode()


def check_credentials(username: str, password: str) -> bool:
    expected_user, expected_password = env("APP_USERNAME"), env("APP_PASSWORD")
    if not expected_user or not expected_password:
        return False
    # Compare digests so the comparison takes the same time whatever the input.
    same_user = hmac.compare_digest(hashlib.sha256(username.encode()).digest(),
                                    hashlib.sha256(expected_user.encode()).digest())
    same_password = hmac.compare_digest(hashlib.sha256(password.encode()).digest(),
                                        hashlib.sha256(expected_password.encode()).digest())
    return same_user and same_password


def _sign(payload: str) -> str:
    return base64.urlsafe_b64encode(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest()).decode().rstrip("=")


def make_token(username: str) -> str:
    # The password's fingerprint is part of the token, so changing APP_PASSWORD signs everyone out.
    payload = f"{username}|{int(time.time()) + LIFETIME}|{_password_tag()}"
    return f"{base64.urlsafe_b64encode(payload.encode()).decode()}.{_sign(payload)}"


def _password_tag() -> str:
    return hashlib.sha256((env("APP_PASSWORD") or "").encode()).hexdigest()[:8]


def read_token(token: str | None) -> str | None:
    """The username if the token is genuine and unexpired, else None."""
    if not token or "." not in token:
        return None
    encoded, signature = token.rsplit(".", 1)
    try:
        payload = base64.urlsafe_b64decode(encoded.encode()).decode()
        username, expires, tag = payload.split("|")
    except (ValueError, UnicodeDecodeError):
        return None
    if not hmac.compare_digest(signature, _sign(payload)):
        return None
    if int(expires) < time.time() or tag != _password_tag():
        return None
    return username
