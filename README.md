<p align="center"><strong>HUST · NING KANG LAB &nbsp;&nbsp; / &nbsp;&nbsp; MICROBIOME RETRIEVAL</strong></p>

<h1 align="center">MGM-Seek</h1>

<p align="center">
  <strong>Search microbiome samples across studies.</strong><br>
  Build an index once. Retrieve individual reference samples from an abundance profile.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#from-abundance-tables">Abundance tables</a> &nbsp; · &nbsp;
  <a href="#cross-study-search">Cross-study search</a> &nbsp; · &nbsp;
  <a href="docs/index-format.md">Index design</a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/LudensZhang/MGM2">Weights</a>
</p>

```text
Reference profiles   ──  createdb  ──▶  local index
                                            │
Query profile        ──  search    ──────────┴──▶  ranked samples.tsv
```

MGM-Seek ranks the frozen, text-aligned community embeddings of the [MGM2 foundation model](https://github.com/HUST-NingKang-Lab/MGM2) by cosine similarity. Each hit is a sample ID that you can join to study metadata. Search needs neither a text prompt nor a host or disease label.

## Quick start

Python 3.10 or later. This example uses **synthetic three-coordinate vectors** to check the commands without downloading weights.

```bash
git clone https://github.com/HUST-NingKang-Lab/MGM-Seek.git
cd MGM-Seek
python -m pip install .
python examples/demo.py
mgm-seek createdb reference.npz demo.mgmdb
mgm-seek inspect demo.mgmdb
mgm-seek search query.npz demo.mgmdb -k 2
```

```text
query   target  rank  cosine      study
X01     A01     1     1.00000000
X01     B01     2     0.80000001
```

Already using `mgm2-embed`? Replace the demo files with your own NPZ exports from the same checkpoint. Pass multiple reference files before the database name to build an index from shards.

## From abundance tables

Install the encoder and download just the XLarge checkpoint and the 99% OTU feature bank. The model and its feature bank stay outside the database.

```bash
python -m pip install '.[encoder]' huggingface-hub
hf download LudensZhang/MGM2 --revision v2.1.1 --local-dir ../MGM2-models \
  --include 'models/xlarge/*' 'embeddings/otus_99_embeddings.h5'
MODEL=../MGM2-models/models/xlarge
BANK=../MGM2-models/embeddings/otus_99_embeddings.h5
```

Use a CSV with **OTUs in rows** and **samples in columns**. The first column contains identifiers from the bank. Use non-negative counts or relative abundances, not a distance matrix. For custom ASVs, prepare a matching [sequence embedding bank](https://github.com/HUST-NingKang-Lab/MGM2#encoding-your-own-sequences).

```bash
mgm-seek createdb examples/references.csv reef.mgmdb --model "$MODEL" --embeddings "$BANK"
mgm-seek search examples/queries.csv reef.mgmdb --model "$MODEL" --embeddings "$BANK" -k 3 -o hits.tsv
```

Cache the vectors with `mgm-seek encode table.csv samples.npz --model "$MODEL" --embeddings "$BANK"`. Add `--device cuda:0` to move **encoding** to a GPU. The exact database scan in this CLI uses CPU NumPy and memory-mapped blocks.

## Cross-study search

Use a tab-separated file with the header `sample_id` and `study`. Each ID must have exactly one study assignment. You may use the same metadata file for both commands.

```bash
mgm-seek createdb ref1.npz ref2.npz gut.mgmdb --metadata studies.tsv
mgm-seek search new.npz gut.mgmdb --metadata studies.tsv --exclude-study --exclude-self -k 10
```

Exclusions apply **before** top-k selection. A query with fewer than k eligible samples returns only the available hits. The paper's low-overlap experiments additionally filter by pairwise OTU Jaccard from the source tables. That mask is not inferred from embeddings.

## Choose an index

| Mode | XLarge width | What is compared | Input for searching a built index |
|:---|---:|:---|:---|
| `projection` | 4,096 | MGM-Seek, default | MGM2 NPZ with `qwen` |
| `compact` | 513 | Same projection in a QR basis | Raw `cls` plus `--model` |
| `cls` | 512 | Unprojected baseline | MGM2 NPZ with `cls` |

CSV works in every mode with the encoder options. For a compact database, supply `--mode compact --model "$MODEL"` at build time and the same model at search time. See [index design and reproducibility](docs/index-format.md) for storage, tie handling and precision.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

[MIT license](LICENSE) · [Report an issue](https://github.com/HUST-NingKang-Lab/MGM-Seek/issues)
