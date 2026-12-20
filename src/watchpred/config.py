import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

SEED = 42
VALID_START = dt.datetime(2026, 10, 27, 18)
METHODS = ("row_independent", "request_aware")

USER_EMB = [f"feature{i}" for i in range(26, 33)]
POST_EMB = [f"feature{i}" for i in range(40, 47)]
CAT_COLS = [f"feature{i}" for i in range(5, 26)]
TS_COLS = ["feature57", "feature58", "feature59"]
WATCH_COLS = [f"feature{i}" for i in range(475, 522)]
DRIFT_DROP = {f"feature{i}" for i in [*range(255, 287), *range(442, 475)]}
NON_FEAT = {"request_id", "feature1", "feature2", "feature4", "watched", "id"}
ENTITIES = {"user": "feature5", "post": "feature18", "creator": "feature23"}
NN_CATS = [f"feature{i}" for i in (6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 21, 22, 25)]

STRONG_PAIRS = [(30, 46), (32, 43), (31, 44)]
RATIO_PAIRS = [
    (223, 231),
    (224, 232),
    (141, 153),
    (149, 153),
    (221, 229),
    (212, 224),
    (210, 222),
    (211, 223),
    (216, 224),
    (222, 230),
    (240, 243),
    (196, 204),
    (129, 141),
    (240, 244),
    (195, 207),
    (204, 216),
    (71, 72),
    (102, 103),
    (247, 248),
    (221, 230),
]


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class RunConfig:
    data_dir: Path
    out_dir: Path
    method: str = "row_independent"
    debug: bool = False
    keep_cache: bool = False
    lgb_bags: int = 16
    cb_bags: int = 3
    nn_seeds: int | None = None
    neg_keep: float = 0.30
    round_scale: float = 1.15
    n_cpu: int = field(default_factory=lambda: os.cpu_count() or 4)
    device: torch.device = field(default_factory=pick_device)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.data_dir, self.out_dir = Path(self.data_dir), Path(self.out_dir) / self.method
        if self.nn_seeds is None:
            self.nn_seeds = 1 if self.debug or not self.gpu else 8
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)

    @property
    def gpu(self):
        return self.device.type in ("cuda", "mps")

    @property
    def request_context(self):
        return self.method == "request_aware"

    @property
    def work(self):
        return self.out_dir / ("cache_debug" if self.debug else "cache")

    @property
    def train_path(self):
        return self.data_dir / "train.parquet"

    @property
    def test_path(self):
        return self.data_dir / "test.parquet"

    @property
    def train_row_groups(self):
        return [0, 15] if self.debug else None

    @property
    def test_row_groups(self):
        return [10] if self.debug else None

    @property
    def lgb_params(self):
        return dict(
            objective="binary",
            learning_rate=0.0125,
            num_leaves=31,
            min_data_in_leaf=500,
            feature_fraction=0.4,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=30.0,
            max_bin=255,
            metric="auc",
            verbose=-1,
            num_threads=self.n_cpu,
            seed=SEED,
            linear_tree=True,
            linear_lambda=1.0,
        )

    @property
    def cb_params(self):
        return dict(
            loss_function="Logloss",
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=10.0,
            rsm=0.15,
            border_count=254,
            one_hot_max_size=8,
            thread_count=self.n_cpu,
            allow_writing_files=False,
        )

    @property
    def nn_params(self):
        return dict(
            epochs=3,
            hidden=(1024, 512, 256),
            bs=2048,
            lr=0.003,
            wd=1e-3,
            plr=self.gpu,
            plr_k=24,
            plr_d=16,
            plr_sigma=0.5,
            demb=16,
            drop=0.4,
            neg_keep=1.0 if self.gpu else 0.25,
        )
