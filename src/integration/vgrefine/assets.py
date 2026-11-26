"""VGRefine COCO asset handling."""

import json
import os
import zipfile
from typing import Tuple

from .settings import COCO_DIR, COCO_ZIP_BYTES, COCO_ZIP_PATH, COCO_ZIP_URL
from .upstream import ensure_upstream_repo


def _fmt_bytes(value: float) -> str:
    step = 1024.0
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < step or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= step
    return f"{value:.1f} TiB"


def _fmt_eta(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def _download(url: str, dest: str, expect: int | None = None) -> None:
    import requests
    import time

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(2):
        if os.path.exists(dest) and expect is not None and os.path.getsize(dest) == expect:
            return
        headers = {}
        mode = "wb"
        existing = os.path.getsize(dest) if os.path.exists(dest) else 0
        if existing and attempt == 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
        if existing:
            print(f"[download] resuming {url} at {_fmt_bytes(existing)}", flush=True)
        else:
            print(f"[download] starting {url}", flush=True)
        with requests.get(url, headers=headers, stream=True, timeout=120) as response:
            if response.status_code == 416:
                os.remove(dest)
                continue
            response.raise_for_status()
            if response.status_code == 200:
                mode = "wb"
                existing = 0

            total = expect
            if total is None:
                content_range = response.headers.get("Content-Range")
                if content_range and "/" in content_range:
                    total = int(content_range.rsplit("/", 1)[1])
                else:
                    total = int(response.headers.get("Content-Length", 0))

            downloaded = existing
            started = time.time()
            last_report = started
            with open(dest, mode) as handle:
                for chunk in response.iter_content(1 << 20):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_report >= 3.0:
                        last_report = now
                        elapsed = max(now - started, 1e-6)
                        speed = (downloaded - existing) / elapsed
                        if total:
                            pct = 100.0 * downloaded / total
                            eta = (total - downloaded) / speed if speed > 0 else 0.0
                            print(
                                f"[download] {pct:5.1f}%  {_fmt_bytes(downloaded)} / "
                                f"{_fmt_bytes(total)}  {_fmt_bytes(speed)}/s  "
                                f"ETA {_fmt_eta(eta)}",
                                flush=True,
                            )
                        else:
                            print(
                                f"[download] {_fmt_bytes(downloaded)}  "
                                f"{_fmt_bytes(speed)}/s",
                                flush=True,
                            )
        size = os.path.getsize(dest)
        if expect is None or size == expect:
            print(f"[download] done: {_fmt_bytes(size)} -> {dest}", flush=True)
            return
        print(f"[download] incomplete ({size} bytes), retrying", flush=True)
    raise SystemExit(f"Download of {url} failed (size mismatch on {dest}).")


def _extract_zip(zip_path: str, dest_dir: str) -> None:
    import time

    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        total = len(members)
        print(f"[extract] {total} entries -> {dest_dir}", flush=True)
        started = time.time()
        last_report = started
        for index, member in enumerate(members, start=1):
            archive.extract(member, dest_dir)
            now = time.time()
            if now - last_report >= 3.0:
                last_report = now
                elapsed = max(now - started, 1e-6)
                done = index / total if total else 1.0
                eta = (now - started) / done * (1 - done) if done else 0.0
                print(
                    f"[extract] {done * 100:5.1f}%  {index}/{total} entries  "
                    f"ETA {_fmt_eta(eta)}",
                    flush=True,
                )
    print(f"[extract] done: {total} entries", flush=True)


def _coco_root_and_first_image(jsonl_path: str) -> Tuple[str, str]:
    with open(jsonl_path) as handle:
        first = json.loads(handle.readline())
    image_name = first["image"]
    candidates = [COCO_DIR, os.path.join(COCO_DIR, "val2014")]
    for root in candidates:
        if os.path.exists(os.path.join(root, image_name)):
            return root, image_name
    raise SystemExit(f"COCO image {image_name!r} not found under {COCO_DIR}")


def _coco_jsonl_path() -> str:
    from huggingface_hub import hf_hub_download

    from .settings import VGMED_REPO, Q_TYPE

    return hf_hub_download(
        VGMED_REPO, f"COCO_{Q_TYPE}.jsonl", repo_type="dataset", token=os.getenv("HF_TOKEN")
    )


def setup_assets() -> None:
    ensure_upstream_repo()
    jsonl_path = _coco_jsonl_path()
    val_dir = os.path.join(COCO_DIR, "val2014")
    if not os.path.isdir(val_dir):
        os.makedirs(COCO_DIR, exist_ok=True)
        _download(COCO_ZIP_URL, COCO_ZIP_PATH, expect=COCO_ZIP_BYTES)
        _extract_zip(COCO_ZIP_PATH, COCO_DIR)
        os.remove(COCO_ZIP_PATH)

    root, image_name = _coco_root_and_first_image(jsonl_path)
    print(f"Setup OK: jsonl={jsonl_path} coco_root={root} sample={image_name}")
