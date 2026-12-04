"""Exogenous camera and background schedule shared by all ablation arms."""
import hashlib
import json
import random
from pathlib import Path

import torch


class PairedInputs:
    def __init__(self, scene, steps, seed, device="cuda"):
        cameras = sorted(cam.image_name for cam in scene.getTrainCameras())
        n = len(cameras)
        if n != 4 or len(set(cameras)) != n:
            raise ValueError("Expected four distinct training cameras")
        generator = random.Random(seed)
        self.indices = [generator.randrange(n - t % n) for t in range(steps)]
        backgrounds = torch.rand((steps, 3), generator=torch.Generator().manual_seed(seed))
        digest = hashlib.sha256(json.dumps([cameras, self.indices]).encode())
        digest.update(backgrounds.numpy().tobytes())
        (Path(scene.model_path) / "input_schedule.sha256").write_text(digest.hexdigest())
        self.backgrounds = backgrounds.to(device)
