"""Train December candidates or restore the frozen model without rescoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from hashlib import sha256
from src.december import data,split,R,LEGACY_TARGET as TARGET,PriceModel,FIELDS,PARAMS
from src.inference import load_json
from turkey_project import dump,metrics


def scores(y,p):
    assert np.isfinite(p).all()
    return dict(**metrics(y,p),mape=float((abs(y-p)/y).mean()*100),median=float(np.median(abs(y-p))))


def main():
    R.mkdir(parents=True,exist_ok=True)
    TARGET.parent.mkdir(exist_ok=True)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    d,summary=data()
    train,test=split(d,42,.2)
    key=sha256(train.index.to_numpy(dtype="<i8").tobytes()).hexdigest()
    if "--rebuild" in sys.argv:
        selected=load_json("december/selection.json")
        assert selected["train_hash"]==key
    else:
        if (R/"selection.json").exists():
            raise RuntimeError("Use --rebuild")
        fit,valid=split(train,73,.2)
        summary.update(train=len(train),test=len(test),fit=len(fit),validation=len(valid),
                       brands=train.brand.nunique(),newer=int((train.year>=2021).sum()))
        print(summary,flush=True)
        rows=[]
        for name,params in PARAMS.items():
            for param in params:
                model=PriceModel(name,param).fit(fit[FIELDS],fit.price)
                p=model.predict(valid[FIELDS])
                recent=valid.year>=2021
                row=dict(model=name,param=param,**scores(valid.price,p),
                         recent_mae=float(abs(valid.price[recent]-p[recent]).mean()))
                print(row,flush=True)
                rows.append(row)
                del model
        pd.DataFrame(rows).to_csv(R/"validation.csv",index=False)
        best=min(rows,key=lambda r:r["mae"])
        selected=dict(**summary,train_hash=key,winner=best)
        dump(R/"selection.json",selected)
    best=selected["winner"]
    final=PriceModel(best["model"],best["param"]).fit(train[FIELDS],train.price)
    joblib.dump(final,TARGET,compress=3)
    if "--rebuild" in sys.argv:
        return
    p=final.predict(test[FIELDS])
    assert (p>0).all()
    subset=test.year>=2021
    result=dict(model=best["model"],overall=scores(test.price,p),
                recent=scores(test.price[subset],p[subset]),recent_n=int(subset.sum()),
                model_hash=sha256(TARGET.read_bytes()).hexdigest())
    print(result,flush=True)
    dump(R/"evaluation.json",result)
    pd.DataFrame(dict(row=test.index,prediction=p)).to_csv(R/"predictions.csv",index=False)


if __name__=="__main__":
    main()
