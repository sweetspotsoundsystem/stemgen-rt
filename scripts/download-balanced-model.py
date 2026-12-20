#!/usr/bin/env python3
"""Fetch or import the pinned native model used by the default plug-in build."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "balanced/model.json").read_bytes())
NAMES = {"manifest.json", "network.dat", "head.dat"}


def verify(folder):
    if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != NAMES:
        raise ValueError("Expected the complete Balanced model directory")
    for name in NAMES:
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Require a regular file for {name}")
        if name == "manifest.json":
            if (hashlib.sha256(path.read_bytes()).hexdigest() != SPEC["manifest"]
                    or json.loads(path.read_bytes()) != SPEC["model"]):
                raise ValueError("Unrecognized native model manifest")
        else:
            record = SPEC["model"]["files"][name]
            with path.open("rb") as handle:
                if (path.stat().st_size != record["bytes"]
                        or hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]):
                    raise ValueError(f"Size or checksum mismatch in {name}")


def install(destination, archive=None):
    if destination.exists() or destination.is_symlink():
        verify(destination)
        return
    record = SPEC["archive"]
    with (archive.open("rb") if archive else urlopen(record["url"], timeout=60)) as stream:
        blob = stream.read(record["bytes"] + 1)
    if len(blob) != record["bytes"] or hashlib.sha256(blob).hexdigest() != record["sha256"]:
        raise ValueError("Native model archive size or checksum mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".balanced-", dir=destination.parent) as scratch:
        staged = Path(scratch) / "model"
        staged.mkdir()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if set(z.namelist()) != NAMES or len(z.infolist()) != len(NAMES):
                raise ValueError("Unexpected archive layout")
            for item in z.infolist():
                if not stat.S_ISREG(item.external_attr >> 16):
                    raise ValueError("Expected a regular archive member")
                (staged / item.filename).write_bytes(z.read(item))
        verify(staged)
        if destination.is_symlink() or destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)
    verify(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Import an existing balanced-native.zip")
    parser.add_argument("--destination", type=Path, default=ROOT / "model/balanced")
    parser.add_argument("--verify", action="store_true", help="Only verify an installed directory")
    args = parser.parse_args()
    if args.verify:
        verify(args.destination)
    else:
        install(args.destination, args.archive)
    print("Verified", SPEC["release"], SPEC["manifest"])
