"""Grouped grid search. The previous December test fold is excluded."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from src.december import FIELDS, GROUP, R, PriceModel, data, features, split
from src.inference import load_json
from train_december import scores

GRID = {"Ridge": [.1, .5, 1, 2, 5, 10, 50],
        "Extra Trees": [1, 2, 4, 8], "CatBoost": [150, 300, 550, 850]}
K = 3


def folds(train):
    groups = pd.factorize(pd.MultiIndex.from_frame(train[GROUP]))[0]
    seen = np.zeros(len(train), dtype=int)
    for fit, val in GroupKFold(n_splits=K, shuffle=True, random_state=73).split(train, groups=groups):
        assert not np.intersect1d(groups[fit], groups[val]).size
        seen[val] += 1
        yield train.iloc[fit], train.iloc[val]
    assert (seen == 1).all()


def run():
    train, _ = split(data()[0], 42, .2)
    digest = sha256(train.index.to_numpy(dtype="<i8").tobytes()).hexdigest()
    assert digest == load_json("december/selection.json")["train_hash"]
    rows = []
    for fold, (fit, valid) in enumerate(folds(train), 1):
        x = valid[FIELDS]
        for name, params in GRID.items():
            for param in params:
                if name == "CatBoost":
                    # A single boosting trajectory per fold. No early stopping.
                    if param == params[0]:
                        cat = PriceModel(name, max(params)).fit(fit[FIELDS], fit.price)
                        vx = features(x)
                    pred = np.expm1(cat.estimator_.predict(vx, ntree_end=param))
                else:
                    est = PriceModel(name, param).fit(fit[FIELDS], fit.price)
                    pred = est.predict(x)
                    del est
                recent = valid.year >= 2021
                rows.append(dict(fold=fold, model=name, param=param, fit=len(fit), valid=len(x),
                                 **scores(valid.price, pred),
                                 recent_mae=np.abs(valid.price[recent]-pred[recent]).mean()))
                print(fold, name, param, round(rows[-1]["mae"]), flush=True)
            if name == "CatBoost":
                del cat
    table = pd.DataFrame(rows)
    result = table.groupby(["model","param"],as_index=False).agg(
        mae=("mae","mean"), std_mae=("mae","std"), rmse=("rmse","mean"),
        mape=("mape","mean"), r2=("r2","mean"), recent_mae=("recent_mae","mean"))
    table.to_csv(R/"cv_folds.csv",index=False)
    result.sort_values("mae").to_csv(R/"cv_results.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
