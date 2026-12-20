"""Audit the saved test predictions. No new model fitting or parameter selection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
from src.market import extras,IDENTITY,project
from src.data import load_split
from src.december import data, split, R
from train_december import scores,dump


def main():
    x,t,_,_,_=load_split()
    prior=extras(x,t).query("period=='December'")
    _,test=split(data()[0],42,.2)
    keys=project(test.rename(columns={"brand":"marka","model":"seri","variant":"model","km":"kilometre","year":"yil"}))
    mask=~pd.MultiIndex.from_frame(keys[IDENTITY]).isin(pd.MultiIndex.from_frame(prior[IDENTITY]))
    p=pd.read_csv(R/"cv_predictions.csv").set_index("row").prediction
    assert p.index.equals(test.index)
    report={}
    for name,group in [("unused",mask),("unused_recent",mask&(test.year>=2021))]:
        report[name]=dict(n=int(group.sum()),**scores(test.price[group],p[group]))
    print(report)
    dump(R/"cv_prior_audit.json",report)
    print(test.assign(error=abs(test.price-p)).query("year>=2021").groupby("year").error.agg(["size","mean"]))


if __name__=="__main__":
    main()
