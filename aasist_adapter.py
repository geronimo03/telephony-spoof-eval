"""CPU inference for the pretrained AASIST model in this repository."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data_utils import pad
from models.AASIST import Model

ROOT = Path(__file__).resolve().parent
CHECKPOINT_SHA256 = "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0"


class AASISTScorer:
    """Score batches of equal-length 16 kHz mono waveforms. Higher is more genuine."""

    def __init__(self):
        config = json.loads((ROOT / "config/AASIST.conf").read_text())
        path = ROOT / config["model_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Expected the bundled AASIST.pth checkpoint")
        self.samples = config["model_config"]["nb_samp"]
        self.model = Model(config["model_config"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    @torch.inference_mode()
    def score(self, waveforms: np.ndarray) -> np.ndarray:
        """Apply the upstream repeat/crop rule *after* channel simulation."""
        x = np.asarray(waveforms)
        if x.ndim != 2 or not x.size or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("Expected finite float audio shaped [batch, samples]")
        batch = np.stack([pad(row, self.samples) for row in x])
        _, logits = self.model(torch.from_numpy(batch).float())
        if logits.shape != (len(x), 2) or not torch.isfinite(logits).all():
            raise ValueError("Expected two finite logits per waveform")
        # Same score as produce_evaluation_file in main.py. No softmax.
        return logits[:, 1].numpy().copy()
