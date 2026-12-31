"""Run a disjoint partition of the complete locked EMIME manifest."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace

from emime_channel_run import locked, produce

if __name__ == "__main__":
    sp, hashes = locked()
    rows = [r for clips in sp.values() for r in clips]
    part = int(os.environ["SHARD"])
    model = sys.argv[1]
    if part not in range(20) or model not in ("aasist", "mms"):
        raise ValueError("Unexpected partition or model")
    selected = rows[len(rows)*part//20:len(rows)*(part+1)//20]
    args = SimpleNamespace(action="score", model=model, speaker=None, threads=3,
                           pilot_repo=Path("../AntiDeepfake"),
                           checkpoint=Path("../model.safetensors"),
                           cache_only=False, out=Path("runs/shards"))
    produce(args, {f"part-{part}": selected}, hashes)
