"""Rent a GPU on Akash (through the Console API) and serve an LLM there for the pipeline's --backend api.

Uses the Console account's credits: needs a Console API key in $AKASH_API_KEY (or an AKASH_API_KEY=...
line in the repo's git-ignored .env). Steps, from the repo root:

  python deploy/akash/akash_llm.py up        # create the deployment, wait for bids, list them with $/hour
  python deploy/akash/akash_llm.py lease     # rent the cheapest bid (or --provider akash1...)
  python deploy/akash/akash_llm.py wait      # wait until the model answers; saves its URL and key to .env
  python src/run_pipeline.py --input data/real_grants.csv --labeled-only --backend api \
      --model Qwen/Qwen3-32B --base-url <url printed by wait> --api-key-env AKASH_LLM_KEY --no-thinking --workers 8
  python deploy/akash/akash_llm.py down      # close the deployment; unspent credit returns to the account
  python deploy/akash/akash_llm.py logs      # container logs (--events for Kubernetes events), to debug startup

A different box (e.g. the fine-tuning one, deploy/akash/finetune/README.md) takes --sdl and its own --state file;
`shell`, `push` and `pull` run a command in it and copy files in and out through the provider (no extra port).

`up` alone costs nothing but holds a small refundable deposit; renting starts at `lease`. As a safety net,
Console closes the deployment by itself RUNTIME_LIMIT_HOURS after the lease starts.
State (the deployment's dseq) is kept in outputs/akash/state.json, which git ignores.
"""

import argparse
import json
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ardook_grants.backends import read_secret  # noqa: E402

API = "https://console-api.akash.network"
SDL_PATH = Path(__file__).with_name("vllm-qwen3-32b.yaml")
STATE = REPO_ROOT / "outputs" / "akash" / "state.json"
ENV_FILE = REPO_ROOT / ".env"
RUNTIME_LIMIT_HOURS = 3
BLOCKS_PER_HOUR = 600  # ~6 s per block
SERVICE = "llm"
USER_AGENT = "ardook-grants-pipeline/1.0"


def use(args) -> None:
    """Point SDL_PATH / STATE at the box chosen on the command line."""
    global SDL_PATH, STATE
    if args.sdl:
        SDL_PATH = Path(args.sdl).resolve()
    if args.state:
        STATE = REPO_ROOT / "outputs" / "akash" / f"{args.state}.json"


def call(method: str, path: str, body: dict | None = None, auth: bool = True) -> dict:
    # A plain client name: Cloudflare in front of the Console API blocks Python's default one (error 1010).
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if auth:
        key = read_secret("AKASH_API_KEY")
        if not key:
            sys.exit("No Console API key: set $AKASH_API_KEY or add AKASH_API_KEY=... to .env")
        headers["x-api-key"] = key
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read().decode()
            return json.loads(text) if text else {}
    except urllib.error.HTTPError as e:
        sys.exit(f"Console API {method} {path} -> {e.code}: {e.read().decode(errors='replace')[:500]}")


def set_env_line(name: str, value: str) -> None:
    """Add or replace NAME=value in .env (git-ignored)."""
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    lines = [line for line in lines if not line.startswith(f"{name}=")] + [f"{name}={value}"]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_state() -> dict:
    if not STATE.exists():
        sys.exit("No deployment yet: run `up` first.")
    return json.loads(STATE.read_text())


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))


def gpu_names(bid: dict) -> str:
    text = json.dumps(bid.get("resources_offer", []))
    found = sorted(set(re.findall(r"model/(\w+)/ram/(\d+Gi)", text)))  # "vendor/nvidia/model/h100/ram/80Gi"
    return ", ".join(f"{m} {r}" for m, r in found) or "?"


def open_bids(dseq: str) -> list[dict]:
    bids = [b["bid"] for b in call("GET", f"/v1/bids?dseq={dseq}").get("data", []) if b["bid"]["state"] == "open"]
    return sorted(bids, key=lambda b: float(b["price"]["amount"]))


def show_bids(bids: list[dict]) -> None:
    print(f"{len(bids)} open bid(s), cheapest first (1 ACT ≈ $1 of Console credit):")
    for i, b in enumerate(bids):
        per_hour = float(b["price"]["amount"]) * BLOCKS_PER_HOUR / 1e6
        print(f"  [{i}] {b['id']['provider']}  {gpu_names(b):10}  {per_hour:6.2f} ACT/hour"
              f"{'  reclaimable with ' + b['reclamation_window'] + ' notice' if b.get('reclamation_window') else ''}")


def up(args) -> None:
    if STATE.exists() and not args.force:
        sys.exit(f"A deployment is already recorded ({load_state()['dseq']}). Run `down` first, or pass --force.")
    key = read_secret("AKASH_LLM_KEY") or secrets.token_urlsafe(32)
    set_env_line("AKASH_LLM_KEY", key)  # the pipeline reads it from .env; never printed
    sdl = SDL_PATH.read_text(encoding="utf-8").replace("__VLLM_API_KEY__", key)
    data = call("POST", "/v1/deployments", {"data": {"sdl": sdl, "name": args.name,
                                                     "runtimeLimitHours": RUNTIME_LIMIT_HOURS}})["data"]
    dseq = data["dseq"]
    save_state({"dseq": dseq, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"Deployment {dseq} created (not renting anything yet). Waiting for bids ...")
    bids = []
    for _ in range(24):
        time.sleep(5)
        bids = open_bids(dseq)
        if bids:
            time.sleep(10)  # give slower providers a moment too
            bids = open_bids(dseq)
            break
    if not bids:
        print("No bids after 2 minutes: no provider matches the SDL right now. Run `down` to release the deposit.")
        return
    show_bids(bids)
    print("\nNext: `lease` (cheapest) or `lease --provider <address>`; `down` to cancel.")


def lease(args) -> None:
    state = load_state()
    bids = open_bids(state["dseq"])
    if not bids:
        sys.exit("No open bids (they expire after a few minutes). Run `down`, then `up` again.")
    bid = next((b for b in bids if b["id"]["provider"] == args.provider), None) if args.provider else bids[0]
    if bid is None:
        sys.exit(f"No open bid from {args.provider}.")
    i = bid["id"]
    call("POST", "/v1/leases", {"leases": [{"dseq": i["dseq"], "gseq": i["gseq"], "oseq": i["oseq"], "provider": i["provider"]}]})
    per_hour = float(bid["price"]["amount"]) * BLOCKS_PER_HOUR / 1e6
    state.update(provider=i["provider"], act_per_hour=round(per_hour, 3), leased=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_state(state)
    print(f"Leased {gpu_names(bid)} from {i['provider']} at {per_hour:.2f} ACT/hour. "
          f"Console closes it after {RUNTIME_LIMIT_HOURS} h at the latest. Next: `wait`.")


def deployment(dseq: str) -> dict:
    return call("GET", f"/v1/deployments/{dseq}")["data"]


def url_of(dep: dict) -> str | None:
    leases = dep.get("leases") or []
    services = ((leases[0].get("status") or {}).get("services") or {}) if leases else {}
    uris = (services.get(SERVICE) or {}).get("uris") or []
    return f"http://{uris[0]}" if uris else None


def wait(args) -> None:
    state = load_state()
    key = read_secret("AKASH_LLM_KEY")
    deadline = time.time() + args.timeout * 60
    url = None
    while time.time() < deadline:
        url = url or url_of(deployment(state["dseq"]))
        if url:
            request = urllib.request.Request(f"{url}/v1/models", headers={"Authorization": f"Bearer {key}",
                                                                         "User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=20) as r:
                    models = [m["id"] for m in json.loads(r.read())["data"]]
                set_env_line("AKASH_LLM_URL", f"{url}/v1")
                state["url"] = f"{url}/v1"
                save_state(state)
                print(f"Ready: {url}/v1 serving {models}")
                return
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
                pass  # still downloading the model (several minutes for 66 GB)
        print(f"  {time.strftime('%H:%M:%S')} not ready yet{' (' + url + ')' if url else ''} ...")
        time.sleep(30)
    sys.exit(f"Not ready after {args.timeout} minutes. Check `status`; `down` stops the charges.")


def status(args) -> None:
    state = load_state()
    dep = deployment(state["dseq"])
    leases = dep.get("leases") or []
    print(json.dumps({"dseq": state["dseq"], "state": dep["deployment"]["state"], "url": url_of(dep),
                      "provider": leases[0]["id"]["provider"] if leases else None,
                      "services": ((leases[0].get("status") or {}).get("services") if leases else None),
                      "act_per_hour": state.get("act_per_hour")}, indent=1))
    print("weekly cost (USD):", call("GET", "/v1/weekly-cost").get("data"))


def provider_socket(scope: list[str], path: str) -> tuple[str, str]:
    """(wss URL for /lease/<dseq>/<gseq>/<oseq>/<path>, a short-lived JWT with `scope`)."""
    state = load_state()
    lease = deployment(state["dseq"])["leases"][0]["id"]
    req = urllib.request.Request(f"{API}/v1/providers/{lease['provider']}", headers={"User-Agent": USER_AGENT})
    host = json.loads(urllib.request.urlopen(req, timeout=60).read())["hostUri"].removeprefix("https://")
    jwt = call("POST", "/v1/create-jwt-token", {"data": {"ttl": 3600, "leases": {"access": "scoped",
                                                                                  "scope": scope}}})["data"]["token"]
    return f"wss://{host}/lease/{state['dseq']}/{lease['gseq']}/{lease['oseq']}/{path}", jwt


def insecure_ssl():
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # providers use self-signed certs; the JWT authenticates
    return ctx


def logs(args) -> None:
    """Recent container logs or Kubernetes events, read from the provider (needs `pip install websockets`)."""
    import asyncio

    import websockets

    kind, query = ("kubeevents", "follow=false") if args.events else ("logs", f"follow=false&tail={args.tail}")
    url, jwt = provider_socket(["logs", "events"], f"{kind}?{query}")
    ctx = insecure_ssl()

    async def read() -> None:
        async with websockets.connect(url, ssl=ctx, additional_headers={"Authorization": f"Bearer {jwt}"}) as ws:
            while True:
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=8))
                except (asyncio.TimeoutError, websockets.ConnectionClosed):
                    return
                print((msg.get("message") or msg.get("note") or str(msg)).rstrip()[:300])

    asyncio.run(read())


def run_shell(command: str, stdin: bytes | None = None, out=None) -> int:
    """Run `sh -c command` in the container; stdout goes to `out` (default: this terminal). Returns the exit code."""
    import asyncio
    import urllib.parse

    import websockets

    query = urllib.parse.urlencode({"service": SERVICE, "podIndex": 0, "tty": 0, "stdin": int(stdin is not None),
                                    "cmd0": "/bin/sh", "cmd1": "-c", "cmd2": command})
    url, jwt = provider_socket(["shell"], f"shell?{query}")
    out = out or sys.stdout.buffer

    async def go() -> int:
        code = None

        def handle(frame) -> None:
            nonlocal code
            if isinstance(frame, str):
                frame = frame.encode()
            kind, payload = frame[0], frame[1:]
            if kind == 100:
                out.write(payload)
                out.flush()
            elif kind == 101:
                sys.stderr.buffer.write(payload)
                sys.stderr.flush()
            elif kind == 102:
                code = int(json.loads(payload or b"{}").get("exit_code", 0))
            elif kind == 103:
                sys.stderr.write(f"shell failed: {payload.decode(errors='replace')}\n")
                code = 1

        ws = await websockets.connect(url, ssl=insecure_ssl(), additional_headers={"Authorization": f"Bearer {jwt}"},
                                      max_size=None, ping_interval=20, ping_timeout=120)
        try:
            if stdin is not None:
                for i in range(0, len(stdin), 1 << 16):
                    await ws.send(b"\x68" + stdin[i : i + (1 << 16)])  # 104 = stdin
            async for frame in ws:
                handle(frame)
        except websockets.ConnectionClosed:  # some providers drop the socket without a close frame when done
            pass
        finally:
            await ws.close()
        return 0 if code is None else code

    return asyncio.run(go())


def shell(args) -> None:
    sys.exit(run_shell(args.command))


def sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def push(args) -> None:
    """Copy a local file into the container (sent on stdin; `head -c` stops at its size, so no EOF is needed)."""
    data = Path(args.local).read_bytes()
    remote = args.remote
    code = run_shell(f"mkdir -p \"$(dirname '{remote}')\" && head -c {len(data)} > '{remote}' && sha256sum '{remote}'",
                     stdin=data, out=(buf := __import__("io").BytesIO()))
    remote_hash = buf.getvalue().decode().split()[0] if buf.getvalue() else ""
    ok = code == 0 and remote_hash == sha256_of(Path(args.local))
    print(f"{'pushed' if ok else 'FAILED'} {args.local} -> {remote} ({len(data) / 2**20:.1f} MB)")
    sys.exit(0 if ok else 1)


def pull(args) -> None:
    """Copy a file out of the container in 16 MB pieces (streamed on stdout), each checked by hash and retried:
    a provider can drop the socket before the last frames arrive."""
    import hashlib
    import io

    def remote(command: str) -> str:
        buf = io.BytesIO()
        run_shell(command, out=buf)
        return buf.getvalue().decode().strip()

    size = int(remote(f"stat -c %s '{args.remote}'"))
    chunk = 16
    pieces = (size + (chunk << 20) - 1) // (chunk << 20)
    local = Path(args.local)
    local.parent.mkdir(parents=True, exist_ok=True)
    with local.open("wb") as f:
        for i in range(pieces):
            dd = f"dd if='{args.remote}' bs=1M skip={i * chunk} count={chunk} status=none"
            want = remote(f"{dd} | sha256sum").split()[0]
            for attempt in range(5):
                buf = io.BytesIO()
                run_shell(dd, out=buf)
                if hashlib.sha256(buf.getvalue()).hexdigest() == want:
                    break
                print(f"  piece {i + 1}/{pieces}: incomplete ({len(buf.getvalue())} bytes), retrying")
            else:
                sys.exit(f"FAILED piece {i + 1}/{pieces} of {args.remote}")
            f.write(buf.getvalue())
            print(f"  {i + 1}/{pieces}", end="\r", flush=True)
    ok = remote(f"sha256sum '{args.remote}'").split()[0] == sha256_of(local)
    print(f"{'pulled' if ok else 'FAILED'} {args.remote} -> {local} ({local.stat().st_size / 2**20:.1f} MB)")
    sys.exit(0 if ok else 1)


def down(args) -> None:
    state = load_state()
    call("DELETE", f"/v1/deployments/{state['dseq']}")
    STATE.unlink()
    print(f"Closed deployment {state['dseq']}; unspent credit returns to the account.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sdl", help=f"deployment file (default: {SDL_PATH.name})")
    parser.add_argument("--state", help="name of the state file in outputs/akash/ (default: state), one per box")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("up", help="create the deployment and list bids")
    p.add_argument("--force", action="store_true")
    p.add_argument("--name", default="ardook-grants-llm")
    p.set_defaults(fn=up)
    p = sub.add_parser("lease", help="rent a bid")
    p.add_argument("--provider", help="provider address (default: cheapest bid)")
    p.set_defaults(fn=lease)
    p = sub.add_parser("wait", help="wait until the model answers")
    p.add_argument("--timeout", type=int, default=45, help="minutes")
    p.set_defaults(fn=wait)
    sub.add_parser("status", help="show the deployment").set_defaults(fn=status)
    p = sub.add_parser("logs", help="recent container logs (or --events); needs `pip install websockets`")
    p.add_argument("--events", action="store_true", help="Kubernetes events instead of logs")
    p.add_argument("--tail", type=int, default=30)
    p.set_defaults(fn=logs)
    p = sub.add_parser("shell", help="run a shell command in the container")
    p.add_argument("command")
    p.set_defaults(fn=shell)
    p = sub.add_parser("push", help="copy a local file into the container")
    p.add_argument("local")
    p.add_argument("remote")
    p.set_defaults(fn=push)
    p = sub.add_parser("pull", help="copy a file out of the container")
    p.add_argument("remote")
    p.add_argument("local")
    p.set_defaults(fn=pull)
    sub.add_parser("down", help="close the deployment").set_defaults(fn=down)
    args = parser.parse_args()
    use(args)
    args.fn(args)


if __name__ == "__main__":
    main()
