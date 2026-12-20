"""Recreate training-only out-of-fold predictions for the 2021–25 specialist."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_split
from src.inference import load_json
from src.vehicle_model import build
from src.preprocessing import make_model_pipeline
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

CACHE=ROOT/"models/oof"
CACHE.mkdir(exist_ok=True)
X,_,y,_,groups=load_split()
for j,fold in enumerate(load_json("cv_manifest.json")["folds"]):
    fit,valid=fold["fit_original_indices"],fold["validation_original_indices"]
    assert set(fit+valid)==set(X.index) and not set(fit)&set(valid)
    mask=X.loc[valid].yil>=2021
    val=X.loc[valid][mask]
    for name in ["cat","rf"]:
        path=CACHE/f"{name}{j}.csv"
        if path.exists():
            continue
        if name=="cat":
            model=build(load_json("v2/selection.json")["params"])
        else:
            params=load_json("model_selection.json")["winner"]["params"]
            params["n_jobs"]=5
            model=make_model_pipeline(RandomForestRegressor(**params),False)
        model.fit(X.loc[fit],y.loc[fit])
        pd.Series(model.predict(val),index=val.index,name=name).to_csv(path)
        print(name,j,len(val),flush=True)
