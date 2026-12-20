"""Training-only selection for newer cars. Evaluation reuses the disclosed June holdout."""
from pathlib import Path
import sys
import hashlib
import joblib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.inference import load_json
from src.market import extras,fit_pool,Comparables,MarketModel,blend,IDENTITY,project
from src.data import load_split
from turkey_project import metrics,dump

R=ROOT/"reports/v3"
M=ROOT/"models"
TARGET=M/"market_v3.joblib"


def scores(y,p):
    return dict(**metrics(y,p),median=float(np.median(abs(y-p))),
                mape=float(np.mean(abs(y-p)/y)*100))


def select(X,y,extra):
    frames=[]
    for j,f in enumerate(load_json("cv_manifest.json")["folds"]):
        tr=f["fit_original_indices"]
        v=X.loc[f["validation_original_indices"]].query("yil>=2021")
        pool,_=fit_pool(X.loc[tr],y.loc[tr],extra)
        peer=Comparables(pool).estimate(v)
        for k in ["rf","cat"]:
            pred=pd.read_csv(M/"oof"/f"{k}{j}.csv",index_col=0)
            assert pred.index.equals(v.index)
            peer[k]=pred[k]
        frames.append(peer.assign(y=y.loc[v.index],fold=j))
    d=pd.concat(frames)
    assert d.index.is_unique and set(d.index)==set(X[X.yil>=2021].index)
    weights={}
    for kind,h in d.groupby("kind"):
        choices=[]
        for a in [0,.15,.30,.45,.60]:
            if kind=="none" and a>0:
                continue
            for b in [0,.2,.4,.6,.8]:
                if a+b>1:
                    continue
                p=(1-a-b)*h.cat+a*h.peer.fillna(0)+b*h.rf
                choices.append((abs(h.y-p).mean(),a,b))
        _,a,b=min(choices)
        weights[kind]=dict(peer=a,rf=b)
    pred=blend(d.cat,d.rf,d,weights)
    result=dict(weights=weights,counts=d.kind.value_counts().to_dict(),
                before=scores(d.y,d.cat),after=scores(d.y,pred))
    print(result,flush=True)
    return result


def evaluate(model,T,y):
    pred=model.predict(T)
    assert np.isfinite(pred).all() and (pred>0).all()
    old=pd.read_csv(R.parent/"v2/final_test_predictions.csv").set_index("original_row_index")
    assert old.index.equals(T.index) and np.allclose(y,old.actual_price)
    recent=T.yil>=2021
    assert np.allclose(pred[~recent],old.predicted_price[~recent])
    result=dict(model="CatBoost + Random Forest + emsal",train_rows=40304,test_rows=len(y),
                test_metrics=scores(y,pred),previous_test_seen=True,
                before=scores(y[recent],old.predicted_price[recent]),after=scores(y[recent],pred[recent]),
                model_sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest())
    print(result)
    dump(R/"final_evaluation.json",result)
    errors=T.assign(original_row_index=T.index,actual_price=y,predicted_price=pred,absolute_error=abs(y-pred))
    errors.to_csv(R/"final_test_predictions.csv",index=False,encoding="utf-8-sig")
    errors["year_segment"]=np.where(recent,"2021–2025","1980–2020")
    rows=[]
    for col in ["year_segment","vites_tipi","yakit_tipi"]:
        for category,group in errors.groupby(col):
            rows.append(dict(dimension=col,category=category,count=len(group),mae=group.absolute_error.mean()))
    pd.DataFrame(rows).to_csv(R/"test_error_segments.csv",index=False)


def main(rebuild=False):
    R.mkdir(exist_ok=True)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    X,T,y,z,_=load_split()
    extra=extras(X,T)
    assert not extra.duplicated(IDENTITY).any()
    assert extra.merge(project(pd.concat([X,T])),on=IDENTITY).empty
    pool,cal=fit_pool(X,y,extra)
    if rebuild:
        frozen=load_json("v3/selection.json")
        assert frozen["pool_size"]==len(pool)
    else:
        if (R/"selection.json").exists():
            raise RuntimeError("Use --rebuild for frozen weights")
        frozen=dict(**select(X,y,extra),calibration=cal,pool_size=len(pool),
                    pool_counts=pool.period.value_counts().to_dict())
        dump(R/"selection.json",frozen)
    model=MarketModel(joblib.load(M/"vehicle_v2.joblib"),joblib.load(M/"final_model.joblib"),
                      pool,frozen["weights"])
    joblib.dump(model,TARGET,compress=3)
    if not rebuild:
        evaluate(model,T,z)


if __name__=="__main__":
    main("--rebuild" in sys.argv)
