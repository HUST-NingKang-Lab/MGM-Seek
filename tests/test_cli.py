import csv
import json

import numpy as np
import pytest

from mgm_seek.cli import main
from mgm_seek.database import select


def store(path, names, data, tag="demo"):
    np.savez(
        path,
        sample_ids=names,
        qwen=np.asarray(data, dtype=float),
        cls=np.asarray(data, dtype=float)[:, ::-1],
        source_checkpoint_sha256=tag,
    )
    return str(path)


def test_rank_boundaries():
    x = np.array([1, 2, 3, 2, 1, -np.inf], float)
    assert select(x, 3).tolist() == [2, 1, 3]
    assert select(x, 2).tolist() == [2, 1]
    assert select(x, 12).tolist() == [2, 1, 3, 0, 4]
    assert not select(np.full(7, -np.inf), 7).size


def test_shards_and_study_filter(tmp_path, capsys):
    refs = store(tmp_path / "r.npz", ["a", "b", "c"], [[1, 0], [1, 0], [0, 2]])
    more = store(tmp_path / "r2.npz", ["d", "e"], [[3, 0], [0, -1]])
    query = store(tmp_path / "q.npz", ["a", "v"], [[1, 0], [0, 2]])
    db = str(tmp_path / "index")
    m = tmp_path / "meta.tsv"
    m.write_text("sample_id\tstudy\na\tA\nb\tB\nc\tC\nd\tD\ne\tA\nv\tC\n")
    main(["createdb", refs, more, db, "--metadata", str(m)])
    assert json.loads(capsys.readouterr().out)["count"] == 5
    main(["inspect", db])
    assert json.loads(capsys.readouterr().out)["dimensions"] == 2
    for n in [1, 2, 4, 20]:
        main(
            [
                "search",
                query,
                db,
                "--metadata",
                str(m),
                "--exclude-study",
                "--top-k",
                "3",
                "--block-size",
                str(n),
            ]
        )
        rows = list(
            csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t")
        )
        assert [r["target"] for r in rows] == ["b", "d", "c", "a", "b", "d"]
        assert [float(r["cosine"]) for r in rows] == [1, 1, 0, 0, 0, 0]
    out = str(tmp_path / "hits.tsv")
    main(["search", query, db, "--exclude-self", "-o", out])
    assert (tmp_path / "hits.tsv").read_text().splitlines()[1].startswith("a\tb\t1\t")
    with pytest.raises(SystemExit):
        main(["search", query, db, "-o", out])
    with pytest.raises(SystemExit):
        main(["search", query, db, "--exclude-study"])
    with pytest.raises(SystemExit):
        main(["createdb", refs, db])


@pytest.mark.parametrize("rows", [[[0, 0]], [[np.nan, 1]], [[1, np.inf]]])
def test_invalid(tmp_path, rows):
    f = store(tmp_path / "bad.npz", ["bad"], rows)
    with pytest.raises(SystemExit):
        main(["createdb", f, str(tmp_path / "db")])
    assert not (tmp_path / "db").exists()


def test_mismatch(tmp_path):
    f = store(tmp_path / "source.npz", ["x"], [[1, 1]])
    g = store(tmp_path / "other.npz", ["y"], [[1, 1]], "other")
    db = str(tmp_path / "index")
    for a in [[f, f], [f, g]]:
        with pytest.raises(SystemExit):
            main(["createdb", *a, db])
    main(["createdb", f, db, "--mode", "cls"])
    with pytest.raises(SystemExit):
        main(["search", g, db, "-o", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        main(["search", f, db, "--block-size", "0"])


def test_blockwise_random(tmp_path, capsys):
    rng = np.random.default_rng(312)
    ref, q = rng.normal(size=(227, 35)), rng.normal(size=(12, 35))
    f = store(tmp_path / "ref.npz", [str(i) for i in range(len(ref))], ref)
    g = store(tmp_path / "q.npz", [str(i) for i in range(len(q))], q)
    db = str(tmp_path / "db")
    main(["createdb", f, db])
    capsys.readouterr()
    main(["search", g, db, "--batch-size", "4", "--block-size", "19"])
    out = list(csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t"))
    expected = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (
        ref / np.linalg.norm(ref, axis=1, keepdims=True)
    ).T
    assert [int(r["target"]) for r in out] == np.argsort(-expected)[
        :, :10
    ].ravel().tolist()
    np.testing.assert_allclose(
        [float(r["cosine"]) for r in out],
        np.sort(expected)[:, ::-1][:, :10].ravel(),
        atol=2e-6,
    )
