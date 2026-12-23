"""Create tiny, artificial vectors to exercise the CLI without a model download."""

import numpy as np

for name, ids, x in [
    ("reference", ["A01", "A02", "B01"], [[1, 0, 0], [0, 1, 0], [0.8, 0.6, 0]]),
    ("query", ["X01"], [[1, 0, 0]]),
]:
    with open(name + ".npz", "xb") as f:
        np.savez(
            f,
            sample_ids=ids,
            qwen=np.asarray(x, dtype="f4"),
            source_checkpoint_sha256="demo-v1",
        )
