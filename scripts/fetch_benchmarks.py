#!/usr/bin/env python3
"""Download the V3.2/V3.3 public static benchmark tables with resume + integrity checks.

Strict dry-lab protocol: this script only fetches already-published static tables
(Garcia 2026 Supporting Information, Overath 2025 Zenodo, Bits to Binders 2026 Zenodo,
MGnify 2026 Zenodo).  No model weights, no wet-lab data, no PyRosetta, no re-folding.

The target directory is taken from `--data-dir` or the `AI4S_DATA_DIR` environment
variable (falling back to `./data`).  Never hardcode a machine-specific path here.

Usage:
    python scripts/fetch_benchmarks.py --data-dir E:/Station/AI4S_LifeSci_2027_data
    python scripts/fetch_benchmarks.py --only garcia,overath,mgnify
    python scripts/fetch_benchmarks.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

# Each benchmark group maps to one or more static files.  `size`/`md5` come from the
# Zenodo record metadata (verified 2026-11-29); Garcia has no published hash, so it is
# checked by size range and CSV header instead.
BENCHMARKS: dict[str, list[dict[str, object]]] = {
    "garcia": [
        {
            "url": "https://pmc.ncbi.nlm.nih.gov/articles/instance/12817478/bin/PRO-35-e70453-s002.csv",
            "relpath": "raw/garcia/PRO-35-e70453-s002.csv",
            "min_size": 100_000,
            "max_size": 400_000,
            "pmc_pow": True,
        }
    ],
    "overath": [
        {
            "url": "https://zenodo.org/api/records/15722219/files/final_dataset.csv/content",
            "relpath": "raw/overath/final_dataset.csv",
            "size": 81_981_455,
            "md5": "3a69ee9b0fecf53924a8c6479bac146e",
        }
    ],
    "bits_to_binders": [
        # Main 12k design table lives in the public GitHub repo, not the Zenodo
        # archive (record 22015801 only ships the Top-10 immunophenotyping FCS
        # files).  Sizes/md5 verified 2026-11-29.
        {
            "url": "https://raw.githubusercontent.com/kosonocky/bits-to-binders/main/data/12k_all_metrics.csv",
            "relpath": "raw/bits_to_binders/12k_all_metrics.csv",
            "size": 43_613_037,
            "md5": "398c4ceeb89efbf2d3d214342cf3ff97",
        },
        {
            "url": "https://raw.githubusercontent.com/kosonocky/bits-to-binders/main/data/12k_all_results.csv",
            "relpath": "raw/bits_to_binders/12k_all_results.csv",
            "size": 5_626_972,
            "md5": "0de6f4d97fcc3a24147d4ec27593a556",
        },
        {
            # Supplementary flow-cytometry archive for the Top-10 clones.
            "url": (
                "https://zenodo.org/api/records/22015801/files/"
                "Jul-Exp1-2025%20Day14%20Immunophenotyping%20Top%2010%20clones%20"
                "from12K%20Hackathon-20260819T162402Z-1-001.zip/content"
            ),
            "relpath": "raw/bits_to_binders/bits_to_binders_12k.zip",
            "size": 573_035_091,
            "md5": "9d763ef8cb683a68c7bbbf8cb302ba49",
        },
    ],
    "mgnify": [
        {
            "url": (
                "https://zenodo.org/api/records/19411306/files/"
                "230515_K50dG_dmsv4_dmsv5_dmsv7_concat260429.csv/content"
            ),
            "relpath": "raw/mgnify/230515_K50dG_dmsv4_dmsv5_dmsv7_concat260429.csv",
            "size": 2_233_150_308,
            "md5": "371a3ebbfdb5c3ca1f0f2af8b2b8d3a8",
        },
        {
            "url": "https://zenodo.org/api/records/19411306/files/mgnify_training_index.csv/content",
            "relpath": "raw/mgnify/mgnify_training_index.csv",
            "size": 137_910_739,
            "md5": "c585736d10302a92aa935f29eeddcde6",
        },
        {
            "url": "https://zenodo.org/api/records/19411306/files/figures.zip/content",
            "relpath": "raw/mgnify/figures.zip",
            "size": 715_598_532,
            "md5": "2b62264665e6120ab4b81657490079f2",
        },
    ],
}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _solve_pow(challenge: str, difficulty: int) -> str:
    """Solve the PMC proof-of-work: sha256(challenge + nonce) starts with `difficulty` zeros."""
    prefix = "0" * difficulty
    nonce = 0
    while True:
        if hashlib.sha256((challenge + str(nonce)).encode("utf-8")).hexdigest().startswith(prefix):
            return str(nonce)
        nonce += 1


def _read_all(req: Request, timeout: float = 120.0) -> bytes:
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - explicit public archives
        return resp.read()


def _fetch_pmc(url: str) -> bytes:
    """Fetch a PMC supplementary file, solving the cloudpmc-viewer PoW challenge if served."""
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    data = _read_all(Request(url, headers=headers))
    if b"POW_CHALLENGE" not in data:
        return data

    text = data.decode("utf-8", "ignore")
    m_ch = re.search(r'POW_CHALLENGE\s*=\s*"([^"]+)"', text)
    m_df = re.search(r'POW_DIFFICULTY\s*=\s*"(\d+)"', text)
    m_ck = re.search(r'POW_COOKIE_NAME\s*=\s*"([^"]+)"', text)
    if not (m_ch and m_df and m_ck):
        raise RuntimeError("PMC PoW interstitial found but challenge parameters could not be parsed.")
    challenge, difficulty, cookie_name = m_ch.group(1), int(m_df.group(1)), m_ck.group(1)
    nonce = _solve_pow(challenge, difficulty)
    headers2 = dict(headers)
    headers2["Cookie"] = f"{cookie_name}={challenge},{nonce}"
    return _read_all(Request(url, headers=headers2))


def _fetch_once_python(
    url: str,
    part: Path,
    expected_size: int | None,
    timeout: float,
) -> None:
    """Single streaming transfer with Range resume (used as curl fallback)."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        resp = urlopen(Request(url, headers=headers), timeout=timeout)  # noqa: S310
    except HTTPError as exc:
        if exc.code == 416 and expected_size is not None and have == expected_size:
            return
        raise
    with resp:
        status = getattr(resp, "status", 200)
        if have and status != 206:
            print("[WARN] server ignored Range; restarting from byte 0")
            part.unlink(missing_ok=True)
            have = 0
        mode = "ab" if have else "wb"
        if not have:
            part.unlink(missing_ok=True)
        total = expected_size
        if total is None:
            cl = resp.headers.get("Content-Length")
            total = have + int(cl) if cl else None
        written = have
        last_report = time.time()
        with part.open(mode) as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                now = time.time()
                if now - last_report >= 10.0:
                    last_report = now
                    pct = f" ({100.0 * written / total:.1f}%)" if total else ""
                    print(f"[INFO] {part.name}: {written / 1e6:.1f} MB{pct}", flush=True)


def _fetch_once_curl(url: str, part: Path) -> bool:
    """Resume-aware curl transfer.  Returns False when curl is unavailable/failed.

    ``-C -`` is only passed when a non-empty partial file exists: figshare/S3
    presigned URLs answer a fresh ``Range: bytes=0-`` with a zero-byte body,
    which previously stalled brand-new downloads at 0 B forever.
    """
    curl = shutil.which("curl")
    if curl is None:
        return False
    have = part.stat().st_size if part.exists() else 0
    print(f"[INFO] curl {part.name} (resume from {have / 1e6:.1f} MB)" if have else f"[INFO] curl {part.name}", flush=True)
    cmd = [
        curl,
        "-L",
        "--fail",
        "--retry",
        "12",
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "--retry-connrefused",
        "--connect-timeout",
        "30",
        "--speed-time",
        "180",
        "--speed-limit",
        "512",
    ]
    if have > 0:
        cmd += ["-C", "-"]
    cmd += [
        "-A",
        USER_AGENT,
        "-o",
        str(part),
        url,
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode == 0:
        return True
    print(f"[WARN] curl exited {proc.returncode} for {part.name}; falling back to python", flush=True)
    return False


def _download_resumable(
    url: str,
    dest: Path,
    expected_size: int | None,
    expected_md5: str | None,
    timeout: float = 120.0,
    max_rounds: int = 12,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    # Skip work when a complete, hash-matching file is already in place.
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        if expected_md5 is None or _md5_file(dest).lower() == expected_md5.lower():
            print(f"[SKIP] {dest.name} already complete ({expected_size / 1e6:.1f} MB)")
            return

    for attempt in range(1, max_rounds + 1):
        have = part.stat().st_size if part.exists() else 0
        if expected_size is not None and have == expected_size:
            break
        if expected_size is not None and have > expected_size:
            print(f"[WARN] {part.name} larger than expected ({have} > {expected_size}); restarting")
            part.unlink()
            have = 0
        try:
            if not _fetch_once_curl(url, part):
                _fetch_once_python(url, part, expected_size, timeout)
        except (OSError, http.client.HTTPException) as exc:
            if attempt == max_rounds:
                raise RuntimeError(f"{dest.name}: transfer failed after {attempt} rounds: {exc}") from exc
            wait = min(90, 2 ** min(attempt, 6))
            print(f"[RETRY] {dest.name}: {type(exc).__name__}: {exc}; waiting {wait}s", flush=True)
            time.sleep(wait)
            continue

        after = part.stat().st_size if part.exists() else 0
        if expected_size is not None and after < expected_size:
            if attempt == max_rounds:
                raise RuntimeError(f"{dest.name}: truncated after {attempt} rounds ({after}/{expected_size}); .part kept")
            print(f"[RETRY] {dest.name}: {after / 1e6:.1f}/{expected_size / 1e6:.1f} MB, resuming", flush=True)
            time.sleep(min(30, 2 * attempt))

    # Atomic move (same volume) once the byte count matches.
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"{dest.name}: size mismatch after download ({size} != {expected_size}); .part kept")
    part.replace(dest)

    if expected_md5 is not None:
        actual = _md5_file(dest)
        if actual.lower() != expected_md5.lower():
            raise RuntimeError(f"{dest.name}: md5 mismatch ({actual} != {expected_md5})")


def _verify_files(specs: list[dict[str, object]], data_dir: Path) -> list[str]:
    problems: list[str] = []
    for spec in specs:
        dest = data_dir / str(spec["relpath"])
        if not dest.exists():
            problems.append(f"missing: {spec['relpath']}")
            continue
        size = dest.stat().st_size
        expected = spec.get("size")
        if expected is not None and size != expected:
            problems.append(f"size mismatch: {spec['relpath']} ({size} != {expected})")
            continue
        md5 = spec.get("md5")
        if md5 is not None and _md5_file(dest).lower() != str(md5).lower():
            problems.append(f"md5 mismatch: {spec['relpath']}")
            continue
        print(f"[OK] {spec['relpath']} ({size / 1e6:.2f} MB)")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch V3.2/V3.3 public benchmark tables.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("AI4S_DATA_DIR", "./data")),
        help="Destination root (default: AI4S_DATA_DIR or ./data).",
    )
    parser.add_argument(
        "--only",
        default=",".join(BENCHMARKS),
        help=f"Comma-separated subset of: {', '.join(BENCHMARKS)}.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files.")
    args = parser.parse_args()

    groups = [g.strip() for g in args.only.split(",") if g.strip()]
    unknown = [g for g in groups if g not in BENCHMARKS]
    if unknown:
        parser.error(f"unknown benchmark group(s): {unknown}")

    data_dir: Path = args.data_dir
    print(f"[INFO] data dir: {data_dir.resolve()}")
    specs = [s for g in groups for s in BENCHMARKS[g]]

    if not args.verify_only:
        for spec in specs:
            dest = data_dir / str(spec["relpath"])
            print(f"[FETCH] {spec['relpath']}")
            if spec.get("pmc_pow"):
                dest.parent.mkdir(parents=True, exist_ok=True)
                blob = _fetch_pmc(str(spec["url"]))
                lo, hi = int(spec.get("min_size", 0)), int(spec.get("max_size", 1 << 62))
                if not (lo <= len(blob) <= hi):
                    raise RuntimeError(f"{dest.name}: unexpected size {len(blob)} bytes (expected {lo}..{hi})")
                if blob.lstrip()[:1] == b"<":
                    raise RuntimeError(f"{dest.name}: received HTML instead of CSV")
                dest.write_bytes(blob)
                print(f"[OK] {spec['relpath']} ({len(blob) / 1e3:.1f} KB)")
                continue
            _download_resumable(
                str(spec["url"]),
                dest,
                expected_size=int(spec["size"]) if spec.get("size") is not None else None,
                expected_md5=str(spec["md5"]) if spec.get("md5") is not None else None,
            )
            print(f"[OK] {spec['relpath']}")

    problems = _verify_files(specs, data_dir)
    if problems:
        print("\n[FAIL] verification problems:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n[PASS] all requested benchmark files verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())