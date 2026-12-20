# Data

Place the three files here (or pass `--data-dir` to the scripts):

| File | Rows | Content |
|---|---:|---|
| `train.parquet` | 1,537,638 | three days of impressions with the label `watched` |
| `test.parquet` | 1,037,090 | the following days, without labels |
| `sample_submission.csv` | 1,037,090 | `id, watched` template (used only to check the prediction file) |

Every row is one impression of a video post to a user. Columns are anonymised (`feature1` ... `feature622`); the pipeline relies on these groups:

| Columns | Used as |
|---|---|
| `feature1` | request timestamp (rows are sorted by it); defines the day-3 validation split |
| `request_id` | groups the impressions served together; **not** used by the row-independent model |
| `feature2`, `feature4` | string identifiers, excluded |
| `feature5`, `feature18`, `feature23` | user, post and creator IDs (analysis only, never model inputs) |
| `feature5` - `feature25` | hashed categorical columns; 16 low-cardinality ones feed CatBoost and the neural net |
| `feature26` - `feature32` | seven 32-d user embeddings |
| `feature40` - `feature46` | seven 32-d post embeddings |
| `feature57` - `feature59` | timestamps, turned into ages relative to `feature1` |
| `feature54` | denominator for the watch-time counters `feature475` - `feature521` |
| remaining numeric columns | activity counters and rates, used as they are |

The files are not part of this repository.
