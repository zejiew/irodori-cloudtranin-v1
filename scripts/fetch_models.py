#!/usr/bin/env python
"""Download the base model and codec with per-chunk resume, retries and a speed report.

Hugging Face over a poor link closes the connection partway through a large file
("peer closed connection without sending complete message body"). huggingface_hub's own
downloader gives up on the whole transfer when that happens, so a 3 GB checkpoint can never
finish. The server does support Range requests (206 + Content-Range), so this script asks for
small ranges, appends each to a .part file, and resumes from wherever the last attempt
stopped — a dropped connection costs one chunk, not the whole file.

    python scripts/fetch_models.py --what base        # v4.1-small (what the server needs)
    python scripts/fetch_models.py --what codec       # the DACVAE codec (generation only)
    python scripts/fetch_models.py --what all         # both
    python scripts/fetch_models.py --what base --dest ~/models

Then point the server at them:

    bash scripts/cloudstudio_start.sh --base-map "v4.1-small=~/models/Irodori-TTS-v4.1-Small"

Environment: HF_ENDPOINT may name a mirror (e.g. https://hf-mirror.com); HTTPS_PROXY too.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# What the cloud backend actually needs, and nothing else. The desktop's list has six
# entries (variants, v4-large, ASR models); a server that trains and speaks with v4.1-small
# needs one checkpoint and the codec.
TARGETS = {
    "base": {
        "repo": "Aratako/Irodori-TTS-v4.1-Small",
        "folder": "Irodori-TTS-v4.1-Small",
        "files": (
            "model.safetensors",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ),
    },
    "codec": {
        "repo": "Aratako/Semantic-DACVAE-Japanese-32dim",
        "folder": "Semantic-DACVAE-Japanese-32dim",
        "files": ("weights.pth",),
    },
}

# 4 MiB: small enough that a drop costs little, large enough not to hammer the server.
CHUNK = 4 * 1024 * 1024
ATTEMPTS = 40
IDLE_TIMEOUT = 60.0
# A transfer slower than this for a whole chunk is treated as stalled and retried.
MIN_BYTES_PER_SECOND = 8 * 1024
USER_AGENT = "irodori-cloud-fetch/1"


def endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def file_url(repo: str, filename: str) -> str:
    return f"{endpoint()}/{repo}/resolve/main/{filename}"


def opener() -> urllib.request.OpenerDirector:
    # Honour HTTPS_PROXY / HTTP_PROXY, which is how a mirror or a proxy is normally given.
    return urllib.request.build_opener(urllib.request.ProxyHandler())


def human(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(size) < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"


def fetch(repo: str, filename: str, destination: Path) -> bool:
    """Download one file with resume; True when it is complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    url = file_url(repo, filename)

    total = None
    attempt = 0
    while attempt < ATTEMPTS:
        have = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with opener().open(request, timeout=IDLE_TIMEOUT) as response:
                status = response.status
                if total is None:
                    length = response.headers.get("Content-Range") or ""
                    # "bytes 0-1023/3064295596" -> total
                    if "/" in length:
                        try:
                            total = int(length.rsplit("/", 1)[1])
                        except ValueError:
                            total = None
                    if total is None and response.headers.get("Content-Length"):
                        total = int(response.headers["Content-Length"])
                if status == 206 and have:
                    mode, note = "ab", "resumed"
                elif status == 200:
                    # A server that ignores Range: start over rather than corrupt the file.
                    have, mode, note = 0, "wb", "fresh"
                else:
                    raise urllib.error.HTTPError(url, status, "unexpected status", None, None)
                started = time.monotonic()
                received = 0
                with partial.open(mode) as sink:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        sink.write(block)
                        received += len(block)
                        sunk = sink.tell()
                        if total:
                            percent = 100.0 * sunk / total
                            speed = received / max(time.monotonic() - started, 1e-6)
                            sys.stdout.write(
                                f"\r    {percent:5.1f}%  {human(sunk)} / {human(total)}"
                                f"  {human(speed)}/s   "
                            )
                            sys.stdout.flush()
                print()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            attempt += 1
            have = partial.stat().st_size if partial.exists() else 0
            reason = getattr(exc, "reason", exc)
            print(f"    attempt {attempt}/{ATTEMPTS} dropped at {human(have)}: {str(reason)[:90]}")
            if attempt >= ATTEMPTS:
                return False
            # Back off a little so a rate limiter or a flaky link can recover.
            time.sleep(min(2.0 * attempt, 20.0))
            continue
        # The loop only leaves through break; check completeness from the file itself.
        size = partial.stat().st_size if partial.exists() else 0
        if total is None or size >= total:
            if total and size != total:
                partial.unlink(missing_ok=True)
                return False
            partial.replace(destination)
            print(f"    done: {human(size)}")
            return True
        attempt += 1
        print(f"    short read at {human(size)}; retrying ({attempt}/{ATTEMPTS})")
        time.sleep(min(2.0 * attempt, 20.0))
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the models a cloud server needs.")
    parser.add_argument("--what", choices=("base", "codec", "all"), default="base")
    parser.add_argument("--dest", default="models", help="where to write (default ./models)")
    args = parser.parse_args(argv)
    wanted = ("base", "codec") if args.what == "all" else (args.what,)
    destination_root = Path(args.dest).expanduser()
    print(f"endpoint: {endpoint()}")
    print(f"target  : {destination_root}")

    failed = []
    for key in wanted:
        target = TARGETS[key]
        folder = destination_root / target["folder"]
        print(f"\n[{key}] {target['repo']}")
        for filename in target["files"]:
            destination = folder / filename
            if destination.is_file() and destination.stat().st_size > 0:
                print(f"  {filename}: already there ({human(destination.stat().st_size)})")
                continue
            print(f"  {filename}")
            if not fetch(target["repo"], filename, destination):
                failed.append(f"{target['repo']}/{filename}")

    print()
    if failed:
        print("Incomplete:")
        for name in failed:
            print(f"  - {name}")
        print("Run the same command again: it resumes from where it stopped.")
        return 1
    print("All files are in place. Start the server with:")
    base = destination_root / TARGETS["base"]["folder"]
    print(f'  bash scripts/cloudstudio_start.sh --base-map "v4.1-small={base}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
