"""Run with python scripts/check_mileage.py. Uses training data only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.december import data,split,TARGET
import numpy as np
from src.unified import catalog, options, price_factors, damage_effect, DAMAGE
from src.data import load_split
from src.price_range import calculate,configs
from src.december_ui import COLORS
import joblib
train,_=split(data()[0],42,.2)
x,_,y,_,_=load_split()
d,j=catalog(train,x,y)
menu=options(d,j)
bundle=(x,j,menu,price_factors(d,j),damage_effect(x,y,j),joblib.load('models/vehicle_v2.joblib'))
model=joblib.load(TARGET)
dist=train.groupby(["color","city"]).size().reset_index(name="count")
ok=none=total=0
before=[]
checks=0
for brand,cars in menu.groupby('brand'):
    cars=cars.head(1)
    try:
        c=configs(cars,x,j)
        none+=c.empty
        out=calculate(model,bundle,cars,None if c.empty else c,(20000,50000),'Tümü','Tümü',{**COLORS,'Silver Gray':'Gri (Gümüş)'},dist,dict.fromkeys(DAMAGE))
        assert (out.price>0).all() and np.isfinite(out.price).all()
        rows=out.price.to_numpy().reshape(-1,11)
        assert np.all(np.diff(rows,axis=1)<=0),brand
        raw=(out.price/out.km_katsayisi).to_numpy().reshape(-1,11)
        if raw[:,-1].mean()>raw[:,0].mean():
            before.append(brand)
            print(brand, np.round(raw.mean(axis=0)[[0,-1]]),np.round(rows.mean(axis=0)[[0,-1]]))
        wide=calculate(model,bundle,cars,None if c.empty else c,(0,300000),'White','İstanbul',COLORS,None,dict.fromkeys(DAMAGE))
        assert np.all(np.diff(wide.price.to_numpy().reshape(-1,11),axis=1)<=0),brand
        checks+=wide.shape[0]
        ok+=1
        total+=len(out)
    except Exception as exc:
        raise RuntimeError(brand) from exc
assert ok==76
print("Brands:",ok,"Without technical details:",none,"Predictions:",total+checks,"Previously increasing:",len(before))
