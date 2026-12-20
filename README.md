# Row-Independent Watch Prediction for Short-Video Feeds

How likely is a user to watch a video post? This project predicts that probability for every impression using only the impression itself. It never looks at the other posts served in the same request, and it never uses statistics computed over the rows being scored. A live feed has to rank candidates this way, and every design choice here follows from that.

The final model blends LightGBM (linear leaves) with a neural network built on periodic feature embeddings. It reaches **0.8418 ROC-AUC** on a held-out day and **0.8352** on the hidden test days. A variant that also uses request size reaches 0.888, but only by breaking row independence, so it is reported and left out.

| Model | Day-3 AUC | Test AUC |
|---|---:|---:|
| LightGBM, linear leaves (16 bags) | 0.84153 | |
| CatBoost (3 bags) | 0.83963 | |
| Neural net, PLR embeddings (8 seeds) | 0.84067 | |
| **Blend: 2/3 LightGBM + 1/3 neural net** | **0.84179** | **0.83522** |
| LightGBM + request size *(breaks row independence, not used)* | 0.88832 | |

Models are tuned on days 1-2, validated on day 3, then refit on all three days. Test AUC is the public 40% split of the hidden labels. Every number is in [`results/metrics.json`](results/metrics.json).

## The data

There are 1.54 M training impressions over three days (4.98% watched) and 1.04 M test impressions from the days after. Each row has about 620 anonymised columns: activity counters for the user, post and creator, hashed categories, seven 32-d user and seven 32-d post embeddings, and timestamps ([`data/README.md`](data/README.md)). Three properties shaped the approach:

- **Drift.** Watch rates move from day to day and many counters are cumulative, so a feature that fits the training days can mislead one day later.
- **Cold start.** 95% of day-3 users are new, and 16% of test impressions show a post never seen in training. ID statistics don't carry far, so the signal has to come from the row's own attributes.
- **Requests.** Impressions arrive in batches of 1 to 24. Batch size is very predictive, but it is only known once the whole batch exists, so the final model may not use it.

<p align="center"><img src="results/figures/data_overview.png" width="100%" alt="Impressions per day, watch rate per day and hour, cold-start rates, impressions per ID, watch rate by post popularity"></p>

## Method

**Features from a single row (653).**
- 516 raw numeric columns, after dropping 65 cumulative counters that drift with time.
- 67 ratios: watch-time counters over post duration, plus pairs of related counts.
- 66 embedding features: 49 user × post dot products, 14 norms and 3 cosines.
- 4 time features: the ages of three timestamps and the hour of day.

The neural network also receives the 448 raw embedding values.

**Drift-aware selection (653 → 407).** A quick LightGBM is fit on day 1 and scored on day 3, so features are judged across a one-day gap. Each feature is shuffled in turn, and any feature whose shuffling *raises* day-3 AUC is dropped. What survives is what carries over in time, not just what fits.

<p align="center"><img src="results/figures/feature_selection.png" width="100%" alt="Permutation importance of the top features and feature groups before and after selection"></p>

**Learners.**
- *LightGBM* with linear leaves: 31 leaves, learning rate 0.0125, 16 bags. Each bag uses all positives and a different 30% of negatives.
- *CatBoost*: depth 6, 16 low-cardinality categorical columns, 3 bags.
- *Neural net*: features are mapped to training quantiles and given periodic (PLR) embeddings. Categorical embeddings, the raw user and post embeddings and 49 learned bilinear user × post scores are added, and everything feeds an MLP (1024-512-256). 8 seeds.

Every learner's logits are corrected for negative subsampling by adding log(keep rate). Boosting rounds, network epochs and blend weights (coordinate descent on a 0.05 grid) are all chosen on day 3. Everything is then refit on all three days, with 15% more boosting rounds. CatBoost ends up with weight 0, so the final prediction is 2/3 LightGBM and 1/3 network. The full hyperparameters are in [`config.py`](src/watchpred/config.py).

**Serving check.** 300 test rows are rebuilt from one-row tables and scored one at a time, as a live system would score them. Every input and output matches the batch run (the largest gap is 3e-6, on the network logit), so no prediction depends on another row.

## Results

<p align="center"><img src="results/figures/validation.png" width="100%" alt="Day-3 AUC per learner and blend, neural net AUC per epoch, ROC curves"></p>

The learners are individually strong and highly correlated (logit correlation 0.97 to 0.99), so blending adds only a little: +0.0003 over LightGBM alone on day 3. Predictions are well calibrated from 0.1% to 30%, and the test predictions follow the day-3 distribution.

<p align="center"><img src="results/figures/predictions.png" width="100%" alt="Distribution of predictions, calibration curve, logit correlation between learners"></p>

For a feed, ranking is what counts. The top 10% of day-3 impressions by predicted score contain 45% of all watches, and the top 20% contain 66%. The gap between day-3 and test AUC comes mostly from cold start. Unseen posts (0.826 AUC) and unseen creators (0.808) are harder than seen ones (0.843), and the test days have nearly twice the share of unseen posts that day 3 has (16% vs 9%).

<p align="center"><img src="results/figures/ranking.png" width="100%" alt="Cumulative gains, precision-recall curves, day-3 AUC for seen and unseen posts and creators"></p>

### How it got here

| Version | Change | Day-3 AUC | Test AUC |
|---|---|---:|---:|
| v1 | LightGBM + XGBoost + PLR network, logit blend | 0.8411 | 0.83470 |
| v2-v4 | CatBoost, count-rate ratios, drift-aware selection, more bags | 0.84137 | 0.83493 |
| v5-v8 | CatBoost retuned, more bags and seeds, serving check | 0.84133 | 0.83500 |
| v9 | network retuned: no swap noise, 24 PLR frequencies, 16-d embeddings | 0.84154 | 0.83519 |
| **v10** | **linear leaves in LightGBM, network learning rate 3e-3** | **0.84179** | **0.83522** |

Day-3 AUC tracked the test score at every step. The row-wise features gave the biggest gain (from 0.8332 on raw columns to about 0.840), followed by network tuning (+0.0012) and linear leaves (+0.0004). Seed noise alone is 0.0004 to 0.0008, so smaller gains were confirmed with 4 to 8 seeds.

Many ideas did not help. These include target and count encodings of IDs, ID embeddings, recency weighting, DCN-v2 and TabM-style networks, a pairwise AUC loss, DART, stacking, k-means neighbour watch rates and velocity features. The row-wise feature space looks saturated: the last gains came from model capacity and blending.

## Request-aware variant (not used)

Requests carry a strong signal. Single-impression requests are watched 15% of the time, while requests of ten or more are watched under 1% of the time. Request size alone scores 0.757 AUC and has the same distribution in train and test. Adding it as one feature (`request_rows`, the number of rows that share a `request_id`) to the same LightGBM lifts day-3 AUC from **0.8397 to 0.8883**. That is more than everything else in this project combined.

<p align="center"><img src="results/figures/request_context.png" width="100%" alt="Watch rate by request size, request-size distribution in train and test"></p>

It is left out because it breaks row independence. The value for one impression depends on the other impressions scored with it, so predictions would change with how rows are batched. A feed that scores one candidate at a time could not compute it, and the serving check would fail. The variant stays in the code for comparison (`--method request_aware`, which skips the serving check). Its 0.8883 comes from a single-LightGBM comparison, not from a full ensemble run.

## Reproducing

You need Python 3.10+, about 15 GB of free disk for the feature cache (deleted after the run unless you pass `--keep-cache`) and 18 GB of RAM. The network uses CUDA or Apple MPS when available; on CPU it runs one seed without PLR embeddings.

```bash
git clone https://github.com/Hrishikesh332/ShareChat-Reccomendation-System.git
cd ShareChat-Reccomendation-System
pip install -e .
```

Put `train.parquet`, `test.parquet` and `sample_submission.csv` in `data/`, then run:

```bash
python scripts/train.py --debug                    # whole pipeline on a small slice, about ten minutes
python scripts/train.py                            # final model
python scripts/train.py --method request_aware     # request-aware variant
python scripts/make_figures.py                     # figures in results/figures
```

The full run took 104 minutes on a 12-core Apple-silicon Mac. Each run writes its metrics, the selected features, per-model logits and test predictions to `outputs/<method>/`.

## Data

The data was provided by [ShareChat](https://sharechat.com) through the ShareChat RecSys Challenge 2026 on Kaggle, which also scored the hidden test labels. It is not included in this repository.
