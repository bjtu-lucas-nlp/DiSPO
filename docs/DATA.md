# Data contract

## Inputs are external

This release does not redistribute interaction data, item metadata, pretrained weights, or trained adapters. Obtain the datasets under their respective terms and prepare the legacy split files below. `noise_ratio=1` is a **legacy file-selection switch**, not a claim that every interaction is corrupted.

Relative to `LEGACY_DATA_ROOT`, `scripts.materialize_legacy_data` selects:

| Dataset | Training | Validation | Clean test |
| --- | --- | --- | --- |
| `movielens` | `movielens/ml-latest-small-processed/noize_ratio/full_noise_train.json` | `movielens/ml-latest-small-processed/noize_ratio/full_noise_vali.json` | `movielens/ml-latest-small-processed/noize_ratio/clean_test.json` |
| `yelp` | `yelp/yelp_dataset_processed/train.json` | `yelp/yelp_dataset_processed/vali.json` | `yelp/yelp_dataset_processed/clean_test.json` |
| `amazon_book` | `amazon/book_processed/train.json` | `amazon/book_processed/vali.json` | `amazon/book_processed/clean_test.json` |
| `amazon_movie` | `amazon/movie_processed/train.json` | `amazon/movie_processed/vali.json` | `amazon/movie_processed/clean_test.json` |
| `amazon_cd` | `amazon/cd_processed/train.json` | `amazon/cd_processed/vali.json` | `amazon/cd_processed/clean_test.json` |

Files may contain a JSON array or JSONL objects, regardless of the `.json` suffix. An illustrative record is:

```json
{
  "userId": "example-user",
  "historyList": ["Historical item A", "Historical item B"],
  "itemList": ["Candidate A", "Candidate B", "Candidate C"],
  "trueSelection": "Candidate B"
}
```

This small record only illustrates the schema. Full-slate v2 experiments require **19 or 20 distinct real candidates**, including exactly one chosen item. Keep the original split, history order, target and candidate contents; reconstructing different slates from the raw public datasets does not reproduce the frozen experiment.

## Frozen artifact

Materialization produces:

```text
manifest.json
catalog.json
train.jsonl
validation.jsonl
test.jsonl
```

Rows contain the rendered `prompt`, `chosen`, full `candidates`, and a frozen `negative_pool`. DPO and S-DPO use prefixes of this same negative pool; v2 reconstructs all real candidates from `candidates` for LPR and mass control. Preserve the artifact and its manifest together.

- MovieLens, Yelp, Amazon Book: `--max_negatives 19`.
- Amazon Movie, Amazon CD: `--max_negatives 3` preserves the experimental preference-pool protocol; it does not shorten the displayed candidate list.
- All five support preference K=3 with full-slate objectives. A K=19 preference comparison is invalid when only three preference negatives were frozen.
- Prompt templates are `movie.txt`, `restaurant.txt`, `book.txt`, `movie.txt`, and `music.txt`, respectively.

## Catalog scope

Without `--catalog_path`, materialization freezes an observed-title union over the splits. This includes item identities observed in validation/test and is explicitly labeled `observed_union`; it must not be presented as an independently sourced ex-ante catalog.

An external catalog may be supplied as a JSON list, a JSON object with a `titles` list, or a line-separated text file. For the formal external-support arm, the training launcher requires a real `SUPPORT_CATALOG_PATH` and `SUPPORT_CATALOG_SCOPE=authoritative_ex_ante`. The label is a provenance assertion by the experimenter, not something the code can prove from the filename.

Do not replace a catalog or modify a frozen artifact after training. Calibration and evaluation verify content hashes and checkpoint bindings. Use a separate run for a changed data/catalog protocol, and evaluate compared methods against the same declared catalog.
