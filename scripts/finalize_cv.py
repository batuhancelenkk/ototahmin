"""Refit the minimum mean validation MAE candidate, then run paired tests."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hashlib import sha256
import joblib
import numpy as np
import pandas as pd
from src.december import FIELDS, R, TARGET as CV_MODEL, PriceModel, data, split
from src.inference import load_json
from src.unified import KM_GRID, mileage_curve
from cross_validate import GRID, K
from train_december import scores
from turkey_project import dump

IDENTITY = ["brand", "model", "year", "variant"]


def paired(y, before, after):
    delta = np.abs(after-y) - np.abs(before-y)
    return dict(n=len(y), before=scores(y,before), after=scores(y,after),
                improved=int((delta < -.005).sum()), worse=int((delta > .005).sum()),
                tied=int((np.abs(delta) <= .005).sum()))


def corrected(model, train, test):
    """Exact Ridge scenario at listed colour/city, no optional adjustments.

    log(1+p) is affine in mileage for fixed inputs. Interpolation is exact.
    Only increasing lines need pooling, using the UI's weighted isotonic fit.
    """
    if model.name != "Ridge":
        raise ValueError("The UI and fast evaluation require an additive Ridge model.")
    x = test[FIELDS]
    pred = model.predict(x)
    start = np.log1p(model.predict(x.assign(km=0)))
    end = np.log1p(model.predict(x.assign(km=300000)))
    np.testing.assert_allclose(np.log1p(pred),start+(end-start)*x.km.to_numpy()/300000)
    lookup = train.groupby(IDENTITY).km.agg(tuple).to_dict()
    keys = list(test[IDENTITY].itertuples(index=False, name=None))
    known = np.array([key in lookup for key in keys])
    after = pred.copy()
    for i in np.flatnonzero(end>start):
        raw = np.expm1(np.linspace(start[i],end[i],len(KM_GRID)))
        after[i] = mileage_curve(raw,x.km.iat[i],lookup.get(keys[i],()))
    return pred, after, known


def main():
    d, stats = data()
    train, test = split(d,42,.2)
    digest = sha256(train.index.to_numpy(dtype="<i8").tobytes()).hexdigest()
    assert digest == load_json("december/selection.json")["train_hash"]
    results = pd.read_csv(R/"cv_results.csv")
    assert set(zip(results.model,results.param)) == {(m,v) for m in GRID for v in GRID[m]}
    best = results.loc[results.mae.idxmin()].to_dict()
    if best["model"]!="Ridge":
        raise ValueError("Review integration before switching to a non-additive model.")
    if "--rebuild" in sys.argv:
        frozen = load_json("december/cv_selection.json")
        assert frozen["train_hash"]==digest and frozen["winner"]==best
    model = PriceModel(best["model"],best["param"]).fit(train[FIELDS],train.price)
    CV_MODEL.parent.mkdir(exist_ok=True)
    if "--rebuild" in sys.argv:
        joblib.dump(model,CV_MODEL,compress=3)
        return
    stats.update(train=len(train),test=len(test),train_hash=digest,brands=train.brand.nunique(),
                 grid=GRID,folds=K,seed=73,winner=best,criterion="mean fold MAE")
    # No test metric participates in candidate selection.
    before,after,known = corrected(model,train,test)
    previous = pd.read_csv(R/"predictions.csv")
    np.testing.assert_array_equal(previous.row,test.index)
    y = test.price.to_numpy()
    masks = dict(overall=np.ones(len(test),bool), recent=test.year.to_numpy()>=2021,
                 year_2025=test.year.to_numpy()==2025, seen=known, unseen=~known)
    report = {key:paired(y[m],before[m],after[m]) for key,m in masks.items() if m.any()}
    report["previous_raw"] = scores(y,previous.prediction.to_numpy())
    old = PriceModel("Ridge",5).fit(train[FIELDS],train.price)
    old_raw,old_fixed,_ = corrected(old,train,test)
    np.testing.assert_allclose(old_raw,previous.prediction,rtol=1e-6)
    report["previous_pair"] = paired(y,old_raw,old_fixed)
    report["model"] = model.name
    dump(R/"cv_selection.json",stats)
    dump(R/"cv_evaluation.json",report)
    pd.DataFrame(dict(row=test.index,prediction=before,corrected=after,seen=known)).to_csv(
        R/"cv_predictions.csv",index=False)
    joblib.dump(model,CV_MODEL,compress=3)
    print(best, report["overall"], flush=True)


if __name__=="__main__":
    main()
