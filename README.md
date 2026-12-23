<h1 align="center">MGM-Seek: Cross-study microbiome search</h1>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+" height="20"></a>
  <a href="https://github.com/HUST-NingKang-Lab/MGM2"><img src="https://img.shields.io/badge/Foundation_model-MGM2-165789?logo=github&amp;logoColor=white" alt="MGM2 foundation model" height="20"></a>
  <a href="https://huggingface.co/LudensZhang/MGM2"><img src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face models" height="20"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-268878" alt="MIT license" height="20"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#search-your-own-data">Your data</a> ·
  <a href="docs/usage.md">Usage guide</a> ·
  <a href="docs/index-format.md">Index design</a> ·
  <a href="https://www.mgm2atlas.com/">MGM2 Atlas</a>
</p>

**MGM-Seek** finds reference microbiomes for a query sample, even when the
communities share few taxa. It uses the [MGM2 foundation model](https://github.com/HUST-NingKang-Lab/MGM2)
to represent each community as a single vector. Build a database once, then
search it with new samples to retrieve ranked sample IDs, similarity scores
and study identifiers.

<p align="center">
  <img src="docs/assets/workflow.png" alt="MGM-Seek encodes an OTU profile with MGM2-XLarge, projects its community embedding and ranks reference samples by cosine similarity." width="900">
</p>

## Quick start

Try the complete workflow with the included synthetic embeddings. This example
requires Python 3.10 or later and runs on CPU without a model download.

### 1. Install MGM-Seek

```bash
git clone https://github.com/HUST-NingKang-Lab/MGM-Seek.git
cd MGM-Seek
python -m pip install .
```

### 2. Build a reference database

```bash
python examples/demo.py
mgm-seek createdb reference.npz demo.mgmdb --metadata examples/studies.tsv
```

### 3. Search across studies

```bash
mgm-seek search query.npz demo.mgmdb -k 2 \
  --metadata examples/studies.tsv --exclude-study
```

| Query | Target | Rank | Cosine similarity | Study |
| :--- | :--- | ---: | ---: | :--- |
| X01 | A01 | 1 | 1.000 | Study-A |
| X01 | B01 | 2 | 0.800 | Study-B |

The search excludes samples from the query study before ranking. Add
`-o hits.tsv` to save the results, then use `target` to look up each sample in your metadata.

## Search your own data

| Starting point | Workflow |
| :--- | :--- |
| OTU counts or relative abundances | [Encode a community table with MGM2](docs/usage.md#abundance-tables) |
| Embeddings from `mgm2-embed` | [Index one or more NPZ files](docs/usage.md#precomputed-embeddings) |
| Samples from multiple studies | [Filter by study or sample ID](docs/usage.md#cross-study-search) |
| Large reference collections | [Use the compact index](docs/usage.md#compact-index) |

## License

MGM-Seek is released under the [MIT license](LICENSE).
