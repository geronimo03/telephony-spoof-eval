"""Fetch only the WAV prefix and ZIP metadata used in the AntiDeepfake pilot."""
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

REVISION = "848bdd3a2b6e254ff79ab774c867f202cc6a318f"
URL = f"https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/{REVISION}/release_in_the_wild.zip"
# Half-open ranges and hashes from AntiDeepfake/experiments/telephony/fetch_pilot.sh.
PARTS = (
    (0, 36370839, "e350c965b2a24a5678179534f75cd8088e4d880d08cbadeea89232524f1d8c31"),
    (681422363, 681556000, "8a052ea98314c0f7f29963a6e83a5359601aeb3674fd92c6ef3718f662afebd6"),
    (8157989023, 8161489023, "55fd5c6dc24497033905a322767e81d5f7c4e7ed6c38bd31fe6a51c0173fa6bd"),
)


def verify(path):
    if path.stat().st_size != PARTS[-1][1]:
        raise ValueError(f"Unexpected ZIP size for {path}")
    with path.open("rb") as f:
        for start, stop, expected in PARTS:
            f.seek(start)
            if hashlib.sha256(f.read(stop - start)).hexdigest() != expected:
                raise ValueError(f"Failed SHA-256 check at offset {start} in {path}")


def fetch(dest):
    if dest.exists():
        return verify(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "archive"
        part = Path(tmp) / "part"
        with archive.open("xb") as out:
            for start, stop, _ in PARTS:
                print(f"Downloading bytes {start} to {stop - 1}", flush=True)
                subprocess.run([
                    "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                    "--max-filesize", str(stop - start), "--range", f"{start}-{stop - 1}",
                    "--output", str(part), URL,
                ], check=True)
                if part.stat().st_size != stop - start:
                    raise ValueError("The server did not return the requested byte range")
                out.seek(start)
                out.write(part.read_bytes())
        verify(archive)
        os.link(archive, dest)  # Never replace a user's existing download.


if __name__ == "__main__":
    target = Path("telephony-assets/index-128.zip")
    fetch(target)
    print(f"Verified {target}")
