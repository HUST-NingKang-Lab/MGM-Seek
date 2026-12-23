# Index design

An index is a directory. Move its files together. Rebuild at a new location to change the reference collection.

| Entry | Contents |
| --- | --- |
| `index.json` | Schema version, mode, sample count, width, source checkpoint ID and metadata flag |
| `matrix.f32` | Row-major unit vectors, little-endian float32 |
| `samples.npy` | Unique Unicode sample IDs in reference input order |
| `studies.npy` | Optional study per row |
| `basis.npy` | Compact only: the R factor of the final affine map |

## Input contract

An NPZ shard contains one string array `sample_ids`, a scalar string `source_checkpoint_sha256` from the MGM2 release, and a floating point matrix `qwen` or `cls`. Use the raw, unnormalised CLS states for compact mode. Labels and features are row-aligned. Loading uses no pickle. Keep one reference ID per sample across all shards. Model identity is checked from the supplied provenance field; use the same feature space on both sides.

## Geometry

Write the projection as the unit vector along **Wz + b**, where z is the state from the dense, GELU and layer-normalisation steps. Thin QR factorisation of the augmented matrix **[W b] = QR** gives the coordinates **R[z;1]**. Multiplication by Q preserves inner products. The database stores unit vectors in this smaller space and keeps R for all future queries. Float32 round-off may affect near ties.

## Resource use

Storage for N vectors of width d is 4Nd bytes plus identifiers, metadata and the optional basis. The full XLarge and compact rows use 16,384 and 2,052 bytes respectively. A search examines all eligible rows and merges local top-k results, breaking identical scores by reference input order. Adjust `--block-size` to bound the number of resident reference rows and `--batch-size` to set concurrent queries. The query input file is loaded as a whole. Index creation reads one complete shard at a time and tracks IDs across shards. Split very large inputs beforehand.

## Results

Output is UTF-8 TSV, ordered by query then rank. Rank starts at 1. Cosine is rounded for display only. Study is blank when the database has no study annotation. Unmatched queries have no hit rows. Model weights, logs and abundance tables are not included in the database.
