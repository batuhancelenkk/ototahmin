"""Range estimates reuse the point model, with one vote per distinct configuration."""
import numpy as np
import pandas as pd

from src.catalog import TECH
from src.unified import defaults, technical_rows, quote_series


def with_support(result,train,selection):
    """Evidence for each trim and mileage, based only on December training ads."""
    brand,model,year=selection
    group=train[(train.brand==brand)&(train.model==model)&(train.year==year)]
    kms={trim:np.sort(rows.km.to_numpy()) for trim,rows in group.groupby("variant")}
    out=result.copy()
    counts=[]
    for row in out.itertuples():
        values=kms.get(row.donanim,())
        k=row.kilometre
        counts.append(int(np.searchsorted(values,k+25000,side="right")-
                          np.searchsorted(values,k-25000)) if row.method=="Aralık ilanları" else 0)
    out["yakin_ilan"]=counts
    adjusted=(~np.isclose(out.technical,1) | ~np.isclose(out.damage,1) |
              ~np.isclose(out.km_katsayisi,1))
    out["veri_destegi"]=np.select(
        [out.method!="Aralık ilanları",out.yakin_ilan<5,(out.yakin_ilan<20)|adjusted],
        ["Dönem uyarlaması","Sınırlı","Orta"],default="Güçlü")
    return out


def distances(bounds):
    lo,hi=bounds
    if not 0<=lo<=hi<=300000:
        raise ValueError("Kilometre sınırları 0–300.000 arasında ve küçükten büyüğe olmalı.")
    return np.linspace(lo,hi,min(11,hi-lo+1)).round().astype(int)


def configs(cars,june,j):
    """Keep complete pairs on the same source row, preferring the selected year."""
    records=[]
    for idx,item in cars.iterrows():
        rows=technical_rows(j,item)
        if rows.empty:
            continue
        tech=june.loc[rows.index,TECH].copy()
        tech["kasa_tipi"]=tech.kasa_tipi.replace("-",np.nan)
        tech.loc[tech.yakit_tipi=="Elektrik","motor_hacmi"]=np.nan
        tech=tech[tech.motor_gucu.gt(0)&(tech.motor_hacmi.gt(0)|(tech.yakit_tipi=="Elektrik"))]
        for origin,values in tech.drop_duplicates().iterrows():
            records.append(dict(item=idx,source_year=int(j.at[origin,"year"]),variant=item.variant,
                                **{k:values[k] for k in TECH}))
    return pd.DataFrame(records,columns=["item","source_year","variant",*TECH])


def filter_configs(frame,capacity,power):
    for label,bounds in [("Motor hacmi",capacity),("Motor gücü",power)]:
        if bounds and None in bounds:
            raise ValueError(f"{label} için her iki sınırı da gir.")
        if bounds and bounds[0]>bounds[1]:
            raise ValueError(f"{label} alt sınırı üst sınırdan büyük olamaz.")
    keep=frame.motor_gucu.between(*power)
    if capacity:
        keep &= frame.motor_hacmi.between(*capacity)
    return frame[keep]


def calculate(model,bundle,cars,selected,bounds,color,city,palette,distribution,parts):
    june,j,_,factors,damage,cat=bundle
    grid=distances(bounds)
    result=[]
    for idx,item in cars.iterrows():
        group=selected[selected.item==idx] if selected is not None else None
        if group is not None and group.empty:
            continue
        reference=defaults(june,technical_rows(j,item))
        # Without a technical filter compare each trim at its ordinary defaults.
        configs_for_item=[reference] if group is None else group.to_dict("records")
        for spec in configs_for_item:
            values={k:None if pd.isna(spec[k]) else spec[k] for k in TECH}
            values.update(parts)
            prices=quote_series(model,cat,item,reference,values,grid,
                                None if color=="Tümü" else color,palette.get(color),
                                None if city=="Tümü" else city,factors,damage,
                                distribution=distribution,palette=palette)
            for km,price in zip(grid,prices):
                result.append(dict(marka=item.brand_label,seri=item.series_label,yil=item.year,
                    donanim=item.variant,kilometre=int(km),renk=palette.get(color,color),sehir=city,
                    teknik_yil=spec.get("source_year"),**values,**price,data_period="2025-12"))
    if not result:
        raise ValueError("Bu aralıkta eşleşen motor bulunamadı.")
    return pd.DataFrame(result)
