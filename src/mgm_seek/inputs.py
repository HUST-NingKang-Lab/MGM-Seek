"""MGM2 table adapter and portable embedding interchange."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def ids(values, name="sample_ids"):
    if values.ndim != 1 or values.dtype.kind not in "US" or not len(values):
        raise ValueError(f"{name} must be a non-empty vector of strings")
    values = values.astype(str)
    if any(not v.strip() or any(ch in v for ch in "\t\r\n\0") for v in values):
        raise ValueError(f"Empty or invalid {name}")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name}")
    return values


def unit(x):
    if x.ndim != 2 or not x.shape[1] or x.dtype.kind != "f":
        raise ValueError("Expected a floating point matrix with one row per sample")
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm)) or (norm == 0).any():
        raise ValueError("Zero or non-finite embedding")
    return x / norm


def encode(table, output, args):
    if not args.model or not args.embeddings:
        raise ValueError("CSV input requires --model and --embeddings")
    try:
        from mgm2.inference import embed_csv
    except ImportError as exc:
        raise ValueError("Install mgm-seek[encoder] to encode CSV input") from exc
    import csv

    with open(table, encoding="utf-8-sig", newline="") as handle:
        names = next(csv.reader(handle), [])[1:]
        ids(np.asarray(names))
    embed_csv(
        args.model,
        table,
        args.embeddings,
        output,
        fallback_path=args.fallback,
        batch_size=args.batch_size,
        device=args.device,
    )


def load(path, args, mode):
    """Read one shard. A checkpoint ID, sample IDs and representation are mandatory."""
    with TemporaryDirectory() as tmp:
        source = path
        if path.suffix.lower() == ".csv":
            source = Path(tmp) / "vectors.npz"
            encode(path, source, args)
        elif path.suffix.lower() != ".npz":
            raise ValueError("Use an MGM2 .npz archive or a feature-by-sample .csv")
        with np.load(source, allow_pickle=False) as z:
            labels = ids(z["sample_ids"])
            checkpoint = z["source_checkpoint_sha256"].item()
            if not isinstance(checkpoint, str) or not checkpoint.strip():
                raise ValueError("Missing source checkpoint ID")
            raw = z["qwen" if mode == "projection" else "cls"]
            if raw.ndim != 2 or len(raw) != len(labels) or raw.dtype.kind != "f":
                raise ValueError(
                    "Expected a floating point matrix with one row per sample"
                )
            if mode == "compact" and (
                not np.isfinite(raw).all() or (np.linalg.norm(raw, axis=1) == 0).any()
            ):
                raise ValueError("Invalid CLS state")
            return labels, raw if mode == "compact" else unit(raw), checkpoint


class Projector:
    """Store one QR basis with the database, never refit it on queries."""

    def __init__(self, model, checkpoint, basis=None):
        if not model:
            raise ValueError("--model is required for compact projection")
        import torch
        from mgm2 import MGM2

        self.torch = torch
        m = MGM2.from_pretrained(model).eval()
        if m.config["source_checkpoint_sha256"] != checkpoint:
            raise ValueError("Projection head belongs to another checkpoint")
        self.head = m.qwen_head
        if basis is None:
            dec = self.head.decoder
            affine = torch.cat([dec.weight, dec.bias[:, None]], dim=1)
            basis = (
                torch.linalg.qr(affine.detach().double(), mode="reduced")
                .R.float()
                .numpy()
            )
        self.basis = basis

    def __call__(self, raw):
        torch = self.torch
        with torch.inference_mode():
            z = torch.as_tensor(raw, dtype=torch.float32)
            z = self.head.layer_norm(torch.nn.functional.gelu(self.head.dense(z)))
            z = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)
            return unit((z @ torch.as_tensor(self.basis).T).numpy())
