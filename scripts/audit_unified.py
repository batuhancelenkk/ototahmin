"""Check every selectable brand and measure transfer on overlapping held-out vehicles."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from src.inference import ROOT
from src.december import data, split, TARGET
from src.unified import KEY,DAMAGE,TECH,catalog,options,price_factors,damage_effect,defaults,technical_rows,quote
from src.data import load_split
from src.preprocessing import RAW_COLUMNS
from turkey_project import dump
from train_december import scores


def main():
    train,test=split(data()[0],42,.2)
    x,_,y,_,_=load_split()
    d,j=catalog(train,x,y)
    menu=options(d,j)
    factors=price_factors(d,j)
    damage=damage_effect(x,y,j)
    cat=joblib.load(ROOT/"models/vehicle_v2.joblib")
    model=joblib.load(TARGET)
    assert menu.brand.nunique()==76
    assert not menu.duplicated(["brand","model","year","variant"]).any()
    assert menu[menu.source=="dec"].brand.nunique()==26
    for _,item in menu.groupby("brand").head(1).iterrows():
        reference=defaults(x,technical_rows(j,item))
        values={**reference,**dict.fromkeys(DAMAGE)}
        result=quote(model,cat,item,reference,values,50000,"White","Beyaz","İstanbul",factors,damage)
        assert np.isfinite(result["price"]) and result["price"]>0
    # Audit only. No fitting on December test data. Require same trim and year,
    # exclude June rows with identical normalized identity including mileage.
    test_keys,_=catalog(test,x,y)
    both=test_keys.merge(j[KEY].drop_duplicates(),on=KEY)
    keep=both.merge(j[KEY+["km"]].drop_duplicates(),on=KEY+["km"],how="left",indicator=True)
    keep=keep[keep._merge=="left_only"].drop(columns="_merge")
    sample=test_keys.reset_index().merge(keep[KEY+["km"]].drop_duplicates(),on=KEY+["km"]).set_index("index")
    selected=test.loc[sample.index]
    merged=j.join(x[TECH])
    merged["kasa_tipi"]=merged.kasa_tipi.replace("-",np.nan)
    fields=KEY+TECH
    tech=merged.groupby(fields,dropna=False).size().rename("n").reset_index()
    tech["known"]=tech[TECH].notna().sum(axis=1)
    tech=tech.sort_values(["n","known"],ascending=False).drop_duplicates(KEY)
    tech.loc[tech.yakit_tipi=="Elektrik","motor_hacmi"]=np.nan
    lookup=j[KEY+["brand_label","series_label","variant"]].drop_duplicates(KEY)
    profiles=sample[KEY+["km"]].join(tech.set_index(KEY),on=KEY).join(lookup.set_index(KEY),on=KEY)
    colors=dict(zip("White|Gray|Black|Silver Gray|Blue|Red|Smoke Gray|Navy|Brown|Burgundy|Green|Beige|Yellow|Champagne|Orange|Turquoise|Purple|Pink".split("|"),
                    "Beyaz|Gri|Siyah|Gri (Gümüş)|Mavi|Kırmızı|Füme|Lacivert|Kahverengi|Bordo|Yeşil|Bej|Sarı|Şampanya|Turuncu|Turkuaz|Mor|Pembe".split("|")))
    inputs=profiles[TECH].assign(marka=profiles.brand_label,seri=profiles.series_label,model=profiles.variant,
           yil=profiles.year,kilometre=profiles.km,renk=selected.color.map(colors),kimden=None,
           degisen_sayisi=np.nan,boyali_sayisi=np.nan)
    raw=cat.predict(inputs[RAW_COLUMNS])
    city=(model.predict(selected)+1)/(model.predict(selected.assign(city="__neutral__"))+1)
    estimated=raw*city*factors["global_ratio"]
    adjusted=raw*city*profiles.brand.map(factors["brand"]).fillna(factors["global_ratio"]).to_numpy()
    summary=dict(brands=int(menu.brand.nunique()),series=menu.groupby(["brand","model"]).ngroups,
                 combinations=menu.source.value_counts().to_dict(),period=factors,
                 damage_slopes=damage["slopes"],audit_n=len(selected),audit_brands=selected.brand.nunique(),
                 raw=scores(selected.price,raw),general=scores(selected.price,estimated),
                 brand_adjusted=scores(selected.price,adjusted))
    dump(ROOT/"reports/december/unified.json",summary)
    print({k:v for k,v in summary.items() if k!="period"})


if __name__=="__main__":
    main()
