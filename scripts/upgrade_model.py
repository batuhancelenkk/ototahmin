"""Compare against frozen v1 CV, then score the selected challenger once."""
from pathlib import Path
import sys
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from importlib.metadata import version
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.vehicle_model import build
from src.data import load_split
from src.inference import load_json
from turkey_project import metrics,dump

R=ROOT/"reports"/"v2"
TARGET=ROOT/"models"/"vehicle_v2.joblib"
CANDIDATES=[dict(iterations=500,depth=6,learning_rate=.1),
            dict(iterations=1300,depth=8,learning_rate=.075)]


def compare(X,y,groups):
    manifest=load_json("cv_manifest.json")
    assert manifest["source_split_sha256"]==hashlib.sha256((R.parent/"split_manifest.json").read_bytes()).hexdigest()
    scores=[]
    group=pd.Series(groups,index=X.index)
    for i,params in enumerate(CANDIDATES):
        for j,fold in enumerate(manifest["folds"]):
            tr,va=fold["fit_original_indices"],fold["validation_original_indices"]
            assert set(tr+va)==set(X.index) and not set(group.loc[tr]) & set(group.loc[va])
            model=build(params).fit(X.loc[tr],y.loc[tr])
            pred=model.predict(X.loc[va])
            row=dict(candidate=i,fold=j,**metrics(y.loc[va],pred))
            print(row,flush=True)
            scores.append(row)
    df=pd.DataFrame(scores)
    df.to_csv(R/"folds.csv",index=False)
    cv=pd.read_csv(R.parent/"tuning_comparison.csv")[["model","stage","cv_mae","cv_rmse","cv_r2"]]
    for i,group in df.groupby("candidate"):
        cv.loc[len(cv)]=["CatBoost",["baseline","tuned"][i],*group[["mae","rmse","r2"]].mean()]
    cv.to_csv(R/"tuning_comparison.csv",index=False)
    best=cv.loc[cv.cv_mae.idxmin()]
    if best.model!="CatBoost":
        raise RuntimeError("Challenger did not improve CV MAE")
    selection=dict(model="CatBoost",stage=best.stage,cv_mae=best.cv_mae,
                   params=CANDIDATES[int(best.stage=="tuned")],candidates=CANDIDATES,
                   source_sha256=load_json("split_manifest.json")["source_sha256"],
                   catboost=version("catboost"),previous_test_seen=True)
    dump(R/"selection.json",selection)
    return selection


def main():
    R.mkdir(exist_ok=True)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    X,Xt,y,yt,groups=load_split()
    if "--rebuild" in sys.argv:
        selection=load_json("v2/selection.json")
    else:
        if (R/"selection.json").exists():
            raise RuntimeError("Use --rebuild to restore the selected model")
        selection=compare(X,y,groups)
    assert selection["source_sha256"]==load_json("split_manifest.json")["source_sha256"]
    assert selection["catboost"]==version("catboost")
    model=build(selection["params"]).fit(X,y)
    TARGET.parent.mkdir(exist_ok=True)
    joblib.dump(model,TARGET)
    if "--rebuild" in sys.argv:
        return
    pred=model.predict(Xt)
    assert np.isfinite(pred).all() and (pred>0).all()
    result=dict(model="CatBoost",train_rows=len(y),test_rows=len(yt),test_metrics=metrics(yt,pred),
                model_sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest(),previous_test_seen=True)
    print(result)
    dump(R/"final_evaluation.json",result)
    errors=Xt.assign(original_row_index=Xt.index,actual_price=yt,predicted_price=pred,absolute_error=abs(yt-pred))
    errors.to_csv(R/"final_test_predictions.csv",index=False,encoding="utf-8-sig")
    errors["year_segment"]=np.where(errors.yil>2020,"2021–2025","1980–2020")
    rows=[]
    for col in ["year_segment","vites_tipi","yakit_tipi"]:
        for category,group in errors.groupby(col):
            rows.append(dict(dimension=col,category=category,count=len(group),mae=group.absolute_error.mean()))
    pd.DataFrame(rows).to_csv(R/"test_error_segments.csv",index=False)


if __name__=="__main__":
    main()
