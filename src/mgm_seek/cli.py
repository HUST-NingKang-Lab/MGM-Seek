"""MGM-Seek | Search microbiome samples across studies."""

import argparse
import csv
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from . import __version__
from .database import Index, build
from .inputs import encode


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(prog="mgm-seek", description=__doc__)
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    enc = cmds.add_parser("encode", help="encode OTU counts with MGM2")
    enc.add_argument("table", type=Path)
    enc.add_argument("output", type=Path)
    make = cmds.add_parser(
        "createdb", help="build a named database from one or more shards"
    )
    make.add_argument("references", type=Path, nargs="+", help="CSV or MGM2 NPZ")
    make.add_argument("db", type=Path)
    make.add_argument(
        "--mode",
        choices=("projection", "compact", "cls"),
        default="projection",
        help="MGM-Seek (default), QR-compressed MGM-Seek or the CLS control",
    )
    show = cmds.add_parser(
        "inspect", help="check index dimensions and print provenance"
    )
    show.add_argument("db", type=Path)
    search = cmds.add_parser("search", help="rank samples by exact cosine similarity")
    search.add_argument("query", type=Path)
    search.add_argument("db", type=Path)
    search.add_argument(
        "-o", "--output", type=Path, help="write TSV to a new file (default: stdout)"
    )
    search.add_argument("-k", "--top-k", type=positive, default=10)
    search.add_argument(
        "--exclude-self", action="store_true", help="skip equal sample identifiers"
    )
    search.add_argument(
        "--exclude-study", action="store_true", help="skip same-study references"
    )
    search.add_argument(
        "--block-size", type=positive, default=16384, help="reference block size"
    )
    for cmd in [make, search]:
        cmd.add_argument("--metadata", type=Path, help="TSV columns: sample_id, study")
    for cmd in [make, search, enc]:
        cmd.add_argument(
            "--model", type=Path, help="MGM2 model directory (CSV and compact mode)"
        )
        cmd.add_argument(
            "--embeddings", type=Path, help="NTv3 feature bank (CSV input)"
        )
        cmd.add_argument("--fallback", type=Path, help="taxonomy fallback bank for CSV")
        cmd.add_argument(
            "--device", default="cpu", help="MGM2 encoder device, e.g. cuda:0"
        )
        cmd.add_argument("--batch-size", type=positive, default=16)
    args = p.parse_args(argv)
    try:
        if args.cmd == "encode":
            if args.output.suffix.lower() != ".npz":
                p.error("Use an .npz output filename")
            encode(args.table, args.output, args)
        elif args.cmd == "createdb":
            print(json.dumps(build(args), indent=2))
        elif args.cmd == "inspect":
            print(json.dumps(Index(args.db).info, indent=2))
        else:
            index = Index(args.db)
            with (
                TemporaryDirectory(dir=args.output.parent)
                if args.output
                else nullcontext() as temp
            ):
                stage = Path(temp) / "hits" if temp else None
                with (
                    stage.open("w", newline="", encoding="utf-8")
                    if stage
                    else nullcontext(sys.stdout) as f
                ):
                    w = csv.writer(f, delimiter="\t", lineterminator="\n")
                    w.writerow(["query", "target", "rank", "cosine", "study"])
                    w.writerows(index.search(args))
                if stage:
                    args.output.hardlink_to(stage)
    except (
        ValueError,
        KeyError,
        RuntimeError,
        ImportError,
        OSError,
        BadZipFile,
        EOFError,
    ) as exc:
        p.error(str(exc))
