# Using MGM-Seek

[Quick start](../README.md#quick-start) · [Index design](index-format.md) · [Examples](../examples/)

## Abundance tables

From a local clone of MGM-Seek, install the encoder and download the
MGM2-XLarge checkpoint and 99% OTU feature bank.

```bash
python -m pip install '.[encoder]' huggingface-hub
hf download LudensZhang/MGM2 --revision v2.1.1 --local-dir ../MGM2-models \
  --include 'models/xlarge/*' 'embeddings/otus_99_embeddings.h5'
MODEL=../MGM2-models/models/xlarge
BANK=../MGM2-models/embeddings/otus_99_embeddings.h5
```

Use a CSV with **OTUs in rows** and **samples in columns**. The first column contains identifiers from the bank. Use non-negative counts or relative abundances, not a distance matrix. For custom ASVs, prepare a matching [sequence embedding bank](https://github.com/HUST-NingKang-Lab/MGM2#encoding-your-own-sequences).

```bash
mgm-seek createdb examples/references.csv samples.mgmdb --model "$MODEL" --embeddings "$BANK"
mgm-seek search examples/queries.csv samples.mgmdb --model "$MODEL" --embeddings "$BANK" -k 3 -o hits.tsv
```

Cache the vectors with `mgm-seek encode table.csv samples.npz --model "$MODEL" --embeddings "$BANK"`. Add `--device cuda:0` to move **encoding** to a GPU. The exact database scan in this CLI uses CPU NumPy and memory-mapped blocks.

## Precomputed embeddings

If you already have exports from `mgm2-embed`, build the index directly.
Use `qwen` vectors from the same checkpoint for the references and queries.

```bash
mgm-seek createdb ref1.npz ref2.npz collection.mgmdb
mgm-seek inspect collection.mgmdb
mgm-seek search query.npz collection.mgmdb -k 10 -o matches.tsv
```

One reference file is enough. To index several shards, supply them in order
before the database name. Sample identifiers must be unique across shards.

## Cross-study search

Use a [tab-separated file](../examples/studies.tsv) with the header `sample_id` and `study`. Each ID must have exactly one study assignment. You may use the same metadata file for both commands.

```bash
mgm-seek createdb ref1.npz ref2.npz gut.mgmdb --metadata studies.tsv
mgm-seek search new.npz gut.mgmdb --metadata studies.tsv --exclude-study --exclude-self -k 10
```

Exclusions apply **before** top-k selection. A query with fewer than k eligible samples returns only the available hits. The paper's low-overlap experiments additionally filter by pairwise OTU Jaccard from the source tables. That mask is not inferred from embeddings.

## Compact index

| Mode | XLarge width | What is compared | Input for searching a built index |
|:---|---:|:---|:---|
| `projection` | 4,096 | MGM-Seek, default | MGM2 NPZ with `qwen` |
| `compact` | 513 | Same projection in a QR basis | Raw `cls` plus `--model` |
| `cls` | 512 | Unprojected baseline | MGM2 NPZ with `cls` |

CSV works in every mode with the encoder options. For a compact database, supply `--mode compact --model "$MODEL"` at build time and the same model at search time. See [index design and reproducibility](docs/index-format.md) for storage, tie handling and precision.

```bash
mgm-seek createdb ref-cls.npz compact.mgmdb --mode compact --model "$MODEL"
mgm-seek search query-cls.npz compact.mgmdb --model "$MODEL" -k 10
```

The compact workflow uses the encoder installation and model directory
from [Abundance tables](#abundance-tables). Both NPZ files must contain
unnormalised `cls` vectors.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

[Report an issue](https://github.com/HUST-NingKang-Lab/MGM-Seek/issues)
