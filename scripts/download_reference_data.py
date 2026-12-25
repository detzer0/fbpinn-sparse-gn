#!/usr/bin/env python3
"""Fetch the stored FEM reference solutions into ``data/reference``.

The references are hosted outside the git tree (see ``data/README.md``).  Point
``--base-url`` or ``$FBPINN_REFERENCE_URL`` at the release or archive that holds
them and run::

    python scripts/download_reference_data.py --benchmark periodic
    python scripts/download_reference_data.py --benchmark all

Already-extracted benchmarks are skipped unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

# Directory name and archive name per benchmark.
BENCHMARKS = {
    "periodic": "isotropic",
    "diagonal": "anisotropic",
}

# A file that must exist for a benchmark to count as present.
SENTINEL = "fem_quadrature.npz"

DEFAULT_BASE_URL = os.environ.get("FBPINN_REFERENCE_URL", "")


def repository_root():
    """Repository root, assuming this script stays in ``scripts/``."""
    return Path(__file__).resolve().parent.parent


def human(num_bytes):
    """Byte count as a short human-readable string."""
    size = float(num_bytes)

    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.1f} {unit}"

        size /= 1024.0


def download(url, destination):
    """Stream ``url`` to ``destination``, printing progress."""
    print(f"  downloading {url}")

    with urllib.request.urlopen(url) as response:  # noqa: S310 - user supplied
        total = int(response.headers.get("Content-Length", 0))
        done = 0

        with open(destination, "wb") as handle:
            while True:
                chunk = response.read(1 << 20)

                if not chunk:
                    break

                handle.write(chunk)
                done += len(chunk)

                if total:
                    percent = 100.0 * done / total
                    print(
                        f"\r  {human(done)} / {human(total)} ({percent:5.1f}%)",
                        end="",
                        flush=True,
                    )

    print()

    return destination


def extract(archive, target):
    """Extract a ``.zip`` or ``.tar.*`` archive into ``target``."""
    print(f"  extracting {archive.name}")
    target.mkdir(parents=True, exist_ok=True)

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(target)
    else:
        with tarfile.open(archive) as handle:
            # filter="data" refuses absolute paths and links (Python >= 3.12).
            try:
                handle.extractall(target, filter="data")
            except TypeError:  # pragma: no cover - older Python
                handle.extractall(target)


def sha256(path):
    """Hex SHA-256 of a file, for recording what was downloaded."""
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def fetch_benchmark(name, base_url, root, force):
    """Download and extract one benchmark; return True when it is present."""
    directory_name = BENCHMARKS[name]
    target = root / directory_name

    if (target / SENTINEL).exists() and not force:
        print(f"[{name}] already present in {target}, skipping (use --force)")
        return True

    if not base_url:
        print(
            f"[{name}] no --base-url / FBPINN_REFERENCE_URL set.\n"
            f"        Place the files manually in {target} "
            "(see data/README.md)."
        )
        return False

    archive_name = f"{directory_name}.zip"
    url = f"{base_url.rstrip('/')}/{archive_name}"
    staging = root / ".download"
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / archive_name

    print(f"[{name}] -> {target}")

    try:
        download(url, archive)
    except Exception as error:  # noqa: BLE001 - report any transport failure
        print(f"  FAILED: {error}")
        return False

    print(f"  sha256 {sha256(archive)}")
    extract(archive, root)
    archive.unlink(missing_ok=True)

    if not (target / SENTINEL).exists():
        print(
            f"  WARNING: {SENTINEL} not found under {target}. "
            "Does the archive contain the benchmark directory at its root?"
        )
        return False

    print(f"  done: {target}")

    return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fetch the FEM reference solutions used by the mixed "
        "elliptic notebooks.",
    )
    parser.add_argument(
        "--benchmark",
        choices=(*BENCHMARKS, "all"),
        default="all",
        help="which reference to fetch (default: all)",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="base URL holding <benchmark>.zip; defaults to "
        "$FBPINN_REFERENCE_URL",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="destination root (default: <repo>/data/reference)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even when the benchmark is already present",
    )

    args = parser.parse_args(argv)

    root = (
        Path(args.dest).expanduser().resolve()
        if args.dest
        else repository_root() / "data" / "reference"
    )
    root.mkdir(parents=True, exist_ok=True)

    names = list(BENCHMARKS) if args.benchmark == "all" else [args.benchmark]
    results = [fetch_benchmark(n, args.base_url, root, args.force) for n in names]

    shutil.rmtree(root / ".download", ignore_errors=True)

    if all(results):
        print(f"\nAll requested references are in {root}")
        print("Point the notebooks at it with:")
        print(f"  export FBPINN_REFERENCE_DIR={root}")
        return 0

    print("\nSome references are missing; see data/README.md.")

    return 1


if __name__ == "__main__":
    sys.exit(main())
