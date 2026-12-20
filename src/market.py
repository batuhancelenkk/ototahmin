"""Comparable-price model for 2021–25. All inputs are public Kaggle snapshots."""
import hashlib
from pathlib import Path
import re
import unicodedata
import numpy as np
import pandas as pd
from src.inference import ROOT, load_json

KEY=["brand","series","trim","year"]
IDENTITY=KEY+["km"]
COLUMNS=IDENTITY+["price","period"]


def norm(v):
    text=unicodedata.normalize("NFKD",str(v).lower().replace("ı","i"))
    return re.sub("[^a-z0-9]","",text)


def project(x, price=None, period="June"):
    def clean(s):
        mapping={v:norm(v) for v in s.dropna().unique()}
        return s.map(mapping).fillna("")
    brand=clean(x.marka).replace({"mercedesbenz":"mercedes"})
    series=clean(x.seri)
    series.loc[brand=="bmw"]=series[brand=="bmw"].str.removesuffix("serisi")
    data=pd.DataFrame(dict(brand=brand,series=series,trim=clean(x.model),
                           year=x.yil.astype(int),km=x.kilometre.astype(float),period=period))
    if price is not None:
        data["price"]=price
    return data


def read_extra(meta):
    path=ROOT/"data/raw"/meta["filename"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("Unexpected auxiliary snapshot")
    d=pd.read_csv(path,low_memory=False)
    if meta["period"]=="December":
        d=d.rename(columns={"brand":"marka","model":"seri","variant":"model",
                            "km":"kilometre","price":"fiyat","year":"yil"})
        # Ambiguous abbreviated series cannot be mapped safely.
        d=d[~d.model.isna() & ~d.marka.isin(["tesla"])].copy()
    else:
        d=d[d.ilan_tarihi.str.endswith(("Temmuz 2025","Ağustos 2025"),na=False)].copy()
        for col in ("fiyat","kilometre"):
            d[col]=pd.to_numeric(d[col].str.replace(r"\D","",regex=True),errors="coerce")
    d=d[d.yil.between(2021,2025)&d.kilometre.between(0,1000000)&d.fiyat.between(1,100000000)]
    return project(d,d.fiyat,meta["period"])


def extras(X,Xt):
    allowed=project(X)[["brand","series"]].drop_duplicates()
    seen=project(pd.concat([X,Xt]))[IDENTITY]
    sources=[]
    for meta in load_json("extra_sources.json"):
        d=read_extra(meta).merge(allowed,on=["brand","series"])
        d=d[d.trim!=""].groupby(IDENTITY+["period"],as_index=False).price.median()
        d=d.merge(seen.drop_duplicates().assign(seen=True),how="left",on=IDENTITY)
        d=d[d.seen.isna()][COLUMNS]
        sources.append(d)
        seen=pd.concat([seen,d[IDENTITY]],ignore_index=True)
    return pd.concat(sources,ignore_index=True)


def calibrate(train,extra):
    # Estimate June/other price ratios from matched trim/year and similar mileage.
    def median(frame):
        return frame.assign(band=frame.km//25000).groupby(KEY+["band"]).price.median()
    june=median(train)
    combined=[train]
    report={}
    for period,other in extra.groupby("period"):
        ratios=(june/median(other)).dropna()
        ratios=ratios[ratios.between(.5,2)]
        if len(ratios)<30:
            raise ValueError("Not enough common listings to calibrate")
        factor=ratios.median()
        by_brand=ratios.groupby(level="brand").agg(["median","size"])
        factors=(by_brand["median"]*by_brand["size"]+30*factor)/(by_brand["size"]+30)
        combined.append(other.assign(price=other.price*other.brand.map(factors).fillna(factor)))
        report[period]=dict(rows=len(other),groups=len(ratios),ratio=float(factor),
                            by_brand=factors.to_dict())
    return pd.concat(combined,ignore_index=True),report


def fit_pool(X,y,extra):
    train=project(X,y).groupby(IDENTITY+["period"],as_index=False).price.median()
    pool,report=calibrate(train[train.year>=2021],extra)
    return pool[COLUMNS],report


class Comparables:
    def __init__(self,pool):
        self.buckets={}
        for key,block in pool.groupby(["brand","series","year"]):
            self.buckets[key]=(block.trim.to_numpy(),block.km.to_numpy(),block.price.to_numpy())

    def estimate(self,X):
        rows=[]
        for row in project(X).itertuples():
            block=self.buckets.get((row.brand,row.series,row.year))
            if block is None:
                rows.append((np.nan,0,"none"))
                continue
            trims,km,prices=block
            dist=abs(km-row.km)
            close=dist<=max(25000,row.km*.5)
            same=close&(trims==row.trim)&(trims!="")
            if same.sum() in (1,2):
                rows.append((np.median(prices[same]),same.sum(),"sparse"))
                continue
            use=same if same.sum()>=3 else close
            if use.sum()<5 and same.sum()<3:
                rows.append((np.nan,0,"none"))
                continue
            idx=np.where(use)[0]
            idx=idx[np.argsort(dist[idx],kind="stable")[:25]]
            rows.append((np.median(prices[idx]),len(idx),"trim" if same.sum()>=3 else "series"))
        return pd.DataFrame(rows,columns=["peer","count","kind"],index=X.index)


def blend(base,forest,peers,weights):
    alpha=peers.kind.map({k:v["peer"] for k,v in weights.items()}).to_numpy()
    beta=peers.kind.map({k:v["rf"] for k,v in weights.items()}).to_numpy()
    return (1-alpha-beta)*np.asarray(base)+beta*np.asarray(forest)+alpha*peers.peer.fillna(0).to_numpy()


class MarketModel:
    """Only change the targeted years. Both base models were fitted on June training rows."""
    def __init__(self,cat,rf,pool,weights):
        self.cat=cat
        self.rf=rf
        self.reference=Comparables(pool)
        self.weights=weights

    def predict(self,X):
        prices=np.asarray(self.cat.predict(X)).copy()
        idx=X.yil.between(2021,2025).to_numpy()
        if idx.any():
            subset=X.loc[idx]
            prices[idx]=blend(prices[idx],self.rf.predict(subset),self.reference.estimate(subset),self.weights)
        return prices
