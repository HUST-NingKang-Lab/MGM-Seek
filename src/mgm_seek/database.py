"""Immutable directory indexes, with exact, blockwise top-k merging."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .inputs import Projector, load

FORMAT = "mgm-seek/1"


def studies(path, names):
    if path is None:
        return None
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key, item = row["sample_id"], row["study"]
            if (
                key in records
                or not item
                or not item.strip()
                or "\n" in item
                or "\t" in item
            ):
                raise ValueError("Missing or duplicate study metadata")
            records[key] = item
    if any(k not in records for k in names):
        raise ValueError("Metadata must cover every sample")
    return np.asarray([records[k] for k in names])


def build(args):
    db = args.db
    if db.exists():
        raise FileExistsError(f"Choose a new database directory: {db}")
    db.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db.parent) as tmp:
        stage = Path(tmp) / "db"
        stage.mkdir()
        seen, names, head, source, width = set(), [], None, None, None
        with (stage / "matrix.f32").open("xb") as output:
            for path in args.references:
                keys, x, checkpoint = load(path, args, args.mode)
                if seen.intersection(keys):
                    raise ValueError("Duplicate sample across input shards")
                if source is not None and source != checkpoint:
                    raise ValueError("Checkpoint mismatch")
                source = checkpoint
                if args.mode == "compact":
                    if head is None:
                        head = Projector(args.model, source)
                        np.save(stage / "basis.npy", head.basis)
                    x = head(x)
                if width and width != x.shape[1]:
                    raise ValueError("Dimension mismatch")
                width = x.shape[1]
                x.astype("<f4", copy=False).tofile(output)
                seen.update(keys)
                names.extend(keys)
        tags = studies(args.metadata, names)
        if tags is not None:
            np.save(stage / "studies.npy", tags)
        np.save(stage / "samples.npy", np.asarray(names))
        info = {
            "format": FORMAT,
            "mode": args.mode,
            "count": len(names),
            "dimensions": width,
            "source_checkpoint_sha256": source,
            "studies": tags is not None,
        }
        (stage / "index.json").write_text(json.dumps(info, indent=2) + "\n")
        stage.rename(db)
    return info


def select(scores, k):
    """Return largest k scores; earlier input rows win exact ties, even at k."""
    n = min(k, np.isfinite(scores).sum())
    if not n:
        return np.array([], dtype=np.intp)
    limit = np.partition(scores, len(scores) - n)[len(scores) - n]
    above = np.flatnonzero(scores > limit)
    tied = np.flatnonzero(scores == limit)[: n - len(above)]
    keep = np.concatenate([above, tied])
    return keep[np.argsort(-scores[keep], kind="stable")]


class Index:
    def __init__(self, path):
        info = self.info = json.loads((path / "index.json").read_text())
        if info["format"] != FORMAT or info["mode"] not in (
            "projection",
            "compact",
            "cls",
        ):
            raise ValueError("Unknown index format")
        self.path = path
        self.names = np.load(path / "samples.npy", mmap_mode="r", allow_pickle=False)
        self.tags = (
            np.load(path / "studies.npy", mmap_mode="r", allow_pickle=False)
            if info["studies"]
            else None
        )
        shape = info["count"], info["dimensions"]
        data = path / "matrix.f32"
        if (
            data.stat().st_size != 4 * shape[0] * shape[1]
            or self.names.shape != shape[:1]
            or (self.tags is not None and self.tags.shape != self.names.shape)
        ):
            raise ValueError("Inconsistent database; rebuild from the original shards")
        self.matrix = np.memmap(data, mode="r", dtype="<f4", shape=shape)

    def search(self, args):
        keys, queries, source = load(args.query, args, self.info["mode"])
        if source != self.info["source_checkpoint_sha256"]:
            raise ValueError("Checkpoint mismatch")
        if self.info["mode"] == "compact":
            basis = np.load(self.path / "basis.npy", allow_pickle=False)
            queries = Projector(args.model, source, basis)(queries)
        if queries.shape[1] != self.matrix.shape[1]:
            raise ValueError("Dimension mismatch")
        groups = studies(args.metadata, keys)
        if args.exclude_study and (self.tags is None or groups is None):
            raise ValueError(
                "--exclude-study requires metadata for database and queries"
            )
        for first in range(0, len(keys), args.batch_size):
            qs = queries[first : first + args.batch_size]
            state = [(np.empty(0, int), np.empty(0, np.float32)) for _ in qs]
            for start in range(0, len(self.names), args.block_size):
                sl = slice(start, start + args.block_size)
                table = qs @ self.matrix[sl].T
                if not np.isfinite(table).all():
                    raise ValueError("Invalid values in index")
                for j, row in enumerate(table):
                    if args.exclude_self:
                        row[self.names[sl] == keys[first + j]] = -np.inf
                    if args.exclude_study:
                        row[self.tags[sl] == groups[first + j]] = -np.inf
                    prev, old = state[j]
                    ix = select(row, args.top_k)
                    pool = np.concatenate([prev, start + ix])
                    scores = np.concatenate([old, row[ix]])
                    top = select(scores, args.top_k)
                    state[j] = pool[top], scores[top]
            for j, (indices, scores) in enumerate(state):
                for rank, (idx, val) in enumerate(zip(indices, scores), 1):
                    tag = self.tags[idx] if self.tags is not None else ""
                    yield (
                        keys[first + j],
                        self.names[idx],
                        rank,
                        f"{np.clip(val, -1, 1):.8f}",
                        tag,
                    )
