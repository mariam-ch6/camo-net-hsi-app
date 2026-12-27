"""Convert the PyTorch checkpoint into a plain numpy file the app can load.

You only need this if you retrain the model in the notebook and want the app
to use the new weights. It needs PyTorch installed (the app itself does not).

    python tools/convert_weights.py model/camo_unmixing_model.pth model/weights.npz
"""
import sys

import numpy as np
import torch

src = sys.argv[1] if len(sys.argv) > 1 else "model/camo_unmixing_model.pth"
dst = sys.argv[2] if len(sys.argv) > 2 else "model/weights.npz"

state = torch.load(src, map_location="cpu", weights_only=True)
expected = ["encoder.0.weight", "encoder.0.bias", "encoder.2.weight",
            "encoder.2.bias", "encoder.4.weight", "encoder.4.bias", "decoder.weight"]
missing = [k for k in expected if k not in state]
if missing:
    sys.exit(f"Checkpoint is not a CamoUnmixingNet, missing: {missing}")

np.savez(dst, **{k.replace(".", "_"): state[k].numpy().astype(np.float32) for k in expected})
print(f"Wrote {dst}")
for k in expected:
    print(f"  {k:18s} {tuple(state[k].shape)}")
