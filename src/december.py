"""December 2025 pipeline. Only fields reported by the December source."""
from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin
from catboost import CatBoostRegressor
from src.inference import ROOT, load_json

R=ROOT/"reports/december"
TARGET=ROOT/"models/december_cv.joblib"
LEGACY_TARGET=ROOT/"models/december.joblib"
FIELDS=["brand","model","variant","year","km","color","city"]
CATS=["brand","family","trim","color","city"]
NUM=["year","km","annual"]
GROUP=["brand","model","variant","year","km"]
PARAMS={"Ridge":[5,50],"Extra Trees":[8,2],"CatBoost":[300,850]}


def data():
    meta=next(m for m in load_json("extra_sources.json") if m["period"]=="December")
    path=ROOT/"data/raw"/meta["filename"]
    if sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("Aralık CSV sürümü değişmiş.")
    raw=pd.read_csv(path)
    d=raw.dropna(subset=FIELDS+["price"]).copy()
    for k in ("brand","model","variant","city","color"):
        d[k]=d[k].str.strip().str.replace(r"\s+"," ",regex=True)
    d=d[d.year.between(1980,2025)&d.km.between(0,300000)&d.price.gt(0)&(d.city!="Kardzhali")]
    before=len(d)
    d=d.drop_duplicates()
    return d,dict(raw=len(raw),excluded=len(raw)-before,duplicates=before-len(d),clean=len(d))


def split(d,seed,fraction):
    groups=pd.factorize(pd.MultiIndex.from_frame(d[GROUP]))[0]
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(d,groups=groups))
    assert not set(groups[tr])&set(groups[te])
    return d.iloc[tr],d.iloc[te]


def features(x):
    f=x[FIELDS].copy()
    f["family"]=f.brand+"|"+f.model
    f["trim"]=f.family+"|"+f.variant
    f["annual"]=f.km/(2026-f.year)
    return f[CATS+NUM]


class PriceModel(RegressorMixin,BaseEstimator):
    def __init__(self,name,param):
        self.name=name
        self.param=param

    def fit(self,x,y):
        if self.name=="CatBoost":
            self.estimator_=CatBoostRegressor(iterations=self.param,depth=8,learning_rate=.1,
                random_seed=42,cat_features=CATS,thread_count=6,allow_writing_files=False,
                verbose=False,max_ctr_complexity=1)
        elif self.name=="Ridge":
            enc=ColumnTransformer([("categories",OneHotEncoder(handle_unknown="ignore"),CATS),
                                   ("numbers",StandardScaler(),NUM)])
            self.estimator_=make_pipeline(enc,Ridge(alpha=self.param,solver="lsqr",tol=.0001))
        elif self.name=="Extra Trees":
            enc=ColumnTransformer([("categories",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1),CATS),
                                   ("numbers","passthrough",NUM)])
            self.estimator_=make_pipeline(enc,ExtraTreesRegressor(n_estimators=48,min_samples_leaf=self.param,
                    random_state=42,n_jobs=4))
        else:
            raise ValueError(self.name)
        self.estimator_.fit(features(x),np.log1p(y))
        return self

    def predict(self,x):
        return np.expm1(self.estimator_.predict(features(x)))
