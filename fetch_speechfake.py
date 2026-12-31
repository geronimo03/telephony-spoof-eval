"""Download the fixed 200-clip SpeechFake Korean pilot via HTTP Range and curl.

Requires Python 3.10+, curl and access to the public ModelScope dataset.
Use an empty private output directory outside your checkout. Reruns validate
the cached metadata, ZIP central directories and individual WAVs.
SpeechFake © 2025 Ant Group, CC BY 4.0. See upstream LICENSE.txt for caveats.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import struct
import subprocess
import zipfile
import zlib


BASE = "https://www.modelscope.cn/datasets/inclusionAI/SPEECHFAKE/resolve/master/"
# Central directory offsets and lengths for this release. Hashes fail closed
# if master changes. The full audio archives exceed 130 GB combined.
RESOURCES = {
    "metadata.zip": ("metadata/metadata.zip", 0, 44765879,
                     "3e71dec782599b172d5181322b1a30e58c68f862b24b5f686987625ebd4a78d8"),
    "Real.cd": ("Real/CommonVoice.zip", 20591270301, 23346274,
                "1940c7199cfc2b8d5c51c9b7837223085fad1d2361a1eec3d57c3f1ab196a94c"),
    "MD.cd": ("MD/MD.zip", 29634341775, 179013610,
              "9e24bcc2e4d42121a4e944b0e5994e77e95ba167687335fcb4b8ba581f9686f0"),
}
DISKS = {"MD": ("MD/MD.z01", "MD/MD.z02", "MD/MD.zip"), "Real": ("Real/CommonVoice.zip",)}
COUNTS = {"CommonVoice": 2500, "CosyVoice": 30643, "EdgeTTS": 20000,
          "MeloTTS": 20000, "OpenVoice": 9576, "SeedVC": 2509}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(remote, offset, length):
    """Read only the requested byte interval. Reject full archive responses."""
    result = subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
        "--connect-timeout", "25", "--max-time", "300", "--retry", "3",
        "--max-filesize", str(length), "--range", f"{offset}-{offset+length-1}",
        BASE + remote,
    ], stdout=subprocess.PIPE, check=True)
    if len(result.stdout) != length:
        raise ValueError(f"Unexpected response length for {remote} at {offset}")
    return result.stdout


def resource(cache, name):
    remote, offset, length, expected = RESOURCES[name]
    file = cache / name
    content = file.read_bytes() if file.is_file() else fetch(remote, offset, length)
    if digest(content) != expected:
        raise ValueError(f"Wrong SHA256 for {name}. Check cache and source release.")
    if not file.is_file():
        file.write_bytes(content)
    return content


def select(metadata):
    with zipfile.ZipFile(io.BytesIO(metadata)) as archive:
        source = archive.read("metadata/experiments/cross_lingual/test_ko.csv")
    rows = list(csv.DictReader(io.StringIO(source.decode("utf-8-sig"))))
    groups = {key: [] for key in COUNTS}
    for row in rows:
        path = row["file"]
        group = path.split("/")[1]
        real = group == "CommonVoice"
        if (row["language"] != "ko" or ".." in Path(path).parts
                or not path.startswith(("Real/" if real else "MD/") + group + "/ko/")
                or row["label"] != ("bonafide" if real else "spoof")
                or row["model"] != ("-" if real else group)):
            raise ValueError(f"Unexpected metadata for {path}")
        groups[group].append({"path": path, "label": row["label"],
                              "generator": row["generator"], "model": group, "language": "ko"})
    if (len({r["file"] for r in rows}) != len(rows)
            or {k: len(v) for k, v in groups.items()} != COUNTS):
        raise ValueError("Unexpected Korean split")
    chosen = []
    for model, group in groups.items():
        group.sort(key=lambda r: digest(("korean-v1:" + r["path"]).encode()))
        chosen.extend(group[:100 if model == "CommonVoice" else 20])
    return chosen


def zip64_offset(extra):
    # In this release the only ZIP64 field of each selected file is its offset.
    while extra:
        code, length = struct.unpack_from("<HH", extra)
        if code == 1 and length == 8:
            return struct.unpack_from("<Q", extra, 4)[0]
        extra = extra[4+length:]
    raise ValueError("No ZIP64 offset")


def index(data, kind, rows):
    """Map selected entries to disks, offsets, sizes and CRCs in split ZIP64."""
    wanted = {r["path"].removeprefix("Real/").encode(): r["path"]
              for r in rows if r["path"].startswith(kind + "/")}
    entries = {}
    i = 0
    while i < len(data):
        header = struct.unpack_from("<4s6H3I5H2I", data, i)
        if header[0] != b"PK\x01\x02":
            raise ValueError("Invalid central directory")
        n, e, c, disk = header[10:14]
        i += 46
        name = data[i:i+n]
        if name in wanted:
            if header[4] != 8 or header[3] & 1 or max(header[8:10]) > 100_000_000:
                raise ValueError("Unexpected compression, encryption or clip size")
            offset = header[-1]
            if offset == 0xffffffff:
                offset = zip64_offset(data[i+n:i+n+e])
            entries[wanted[name]] = (DISKS[kind][disk], offset, *header[7:10])
        i += n+e+c
    if len(entries) != len(wanted):
        raise ValueError("Missing WAVs in archive")
    return entries


def acquire(out, row, entry):
    source, offset, crc, size, uncompressed = entry
    target = out / row["path"]
    if target.exists():
        data = target.read_bytes()
    else:
        block = fetch(source, offset, size + 512)
        n, e = struct.unpack_from("<HH", block, 26)
        start = 30+n+e
        if (block[:4] != b"PK\x03\x04" or start > 512
                or block[30:30+n] != row["path"].removeprefix("Real/").encode()):
            raise ValueError(f"Local ZIP header mismatch for {row['path']}")
        data = zlib.decompress(block[start:start+size], -15)
    if len(data) != uncompressed or zlib.crc32(data) != crc or data[:4] != b"RIFF":
        raise ValueError(f"Invalid WAV for {row['path']}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return {**row, "sha256": digest(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="private data directory outside Git")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cache = args.out / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    rows = select(resource(cache, "metadata.zip"))
    print("Fixed sample:", Counter(r["model"] for r in rows), flush=True)
    entries = {}
    for kind in DISKS:
        entries.update(index(resource(cache, kind + ".cd"), kind, rows))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(acquire, args.out, r, entries[r["path"]]) for r in rows]
        results = [f.result() for f in futures]
    if len({r["sha256"] for r in results}) != len(results):
        raise ValueError("Duplicate WAV in selected sample")
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {len(results)} distinct WAVs. Manifest in {args.out}")


if __name__ == "__main__":
    main()
