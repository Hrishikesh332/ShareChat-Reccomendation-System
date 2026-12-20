import argparse
import json
from pathlib import Path

from watchpred.config import METHODS, RunConfig
from watchpred.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Train the models, validate on day 3 and write test predictions.")
    ap.add_argument("--method", choices=METHODS, default="row_independent")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="folder with train.parquet and test.parquet")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--debug", action="store_true", help="two train row groups, one test row group, one NN seed")
    ap.add_argument("--keep-cache", action="store_true", help="keep the feature cache after the run")
    ap.add_argument("--lgb-bags", type=int, default=16)
    ap.add_argument("--cb-bags", type=int, default=3)
    ap.add_argument("--nn-seeds", type=int, default=None, help="default: 8 on a GPU, 1 on CPU")
    args = ap.parse_args()
    cfg = RunConfig(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        method=args.method,
        debug=args.debug,
        keep_cache=args.keep_cache,
        lgb_bags=args.lgb_bags,
        cb_bags=args.cb_bags,
        nn_seeds=args.nn_seeds,
    )
    metrics = run(cfg)
    print(json.dumps(metrics["day3_auc"], indent=2))


if __name__ == "__main__":
    main()
