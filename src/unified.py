"""Join the training catalogs and express both price paths in December 2025 TRY."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.isotonic import IsotonicRegression
from src.catalog import TECH, configuration
from src.market import project
from src.inference import make_input
from src.december import FIELDS

KEY = ["brand","model","year","trim"]
UNKNOWN = "Donanım belirtilmemiş"
DAMAGE = ["degisen_sayisi","boyali_sayisi"]
KM_GRID = np.arange(0,300001,10000)


def mileage_curve(prices, km, observed=()):
    """Fit the same decreasing curve for any query, including a single km."""
    log_prices = np.log1p(prices)
    # Give the observed mileage region more influence than distant extrapolations.
    valid=np.asarray(observed)
    valid=valid[(valid>=0)&(valid<=KM_GRID[-1])]
    weights=np.bincount(np.rint(valid/10000).astype(int),minlength=len(KM_GRID))
    weights=weights+1/len(KM_GRID)
    fitted = IsotonicRegression(increasing=False).fit_transform(KM_GRID, log_prices,sample_weight=weights)
    return np.expm1(np.interp(km, KM_GRID, fitted))


def catalog(dec, june, prices):
    j = project(june,prices).rename(columns={"series":"model"})
    j["variant"] = june.model.fillna(UNKNOWN)
    j.loc[june.seri.str.contains("+",regex=False),"model"]+="+"
    j.loc[june.model.str.contains("+",regex=False,na=False),"trim"]+="+"
    j["brand_label"] = june.marka
    j["series_label"] = june.seri
    j["model"] = j.model.where(~((j.brand=="fiat") & (j.model=="500ailesi")), "500")
    d = project(dec.rename(columns={"brand":"marka","model":"seri","variant":"model",
                                    "year":"yil","km":"kilometre"}),dec.price).rename(columns={"series":"model"})
    # Preserve the exact strings expected by the frozen December estimator.
    assert (d.brand==dec.brand).all() and (d.model==dec.model).all()
    d["variant"] = dec.variant
    d.loc[dec.variant.str.contains("+",regex=False,na=False),"trim"]+="+"
    brands = dict(zip(j.brand,j.brand_label))
    series = dict(zip(zip(j.brand,j.model),j.series_label))
    d["brand_label"] = d.brand.map(brands)
    d["series_label"] = [series.get((b,m),m.upper()) for b,m in zip(d.brand,d.model)]
    assert d.brand_label.notna().all() and len(brands)==76
    return d,j


def options(d,j):
    # Prefer December spellings, with the most common December trim first.
    frames=[]
    for label,frame in [("dec",d),("jun",j)]:
        groups=frame.groupby(KEY+["variant","brand_label","series_label"])
        counts=groups.size().rename("n").to_frame()
        counts["observed_km"]=groups.km.agg(tuple)
        ordered=counts.reset_index().sort_values("n",ascending=False)
        frames.append(ordered.drop_duplicates(KEY).assign(source=label))
    return pd.concat(frames,ignore_index=True).drop_duplicates(KEY)


def price_factors(d,j):
    def medians(frame):
        valid=frame[(frame.trim!="") & (frame.km<=300000)]
        return valid.groupby([*KEY,valid.km//25000]).price.median()
    ratio=(medians(d)/medians(j)).dropna()
    ratio=ratio[ratio.between(.5,2)]
    if len(ratio)<50:
        raise ValueError("Yeterli dönem eşleşmesi yok.")
    base=float(ratio.median())
    summary=ratio.groupby(level="brand").agg(["median","size"])
    factors=(summary["median"]*summary["size"]+base*30)/(summary["size"]+30)
    return dict(global_ratio=base,matched=len(ratio),brand=factors.to_dict(),
                groups=summary["size"].to_dict())


def technical_rows(j,choice):
    family=j[(j.brand==choice.brand)&(j.model==choice.model)&(j.trim==choice.trim)]
    if family.empty:
        return family
    distance=(family.year-choice.year).abs()
    return family[(distance==distance.min()) & (distance<=2)]


def defaults(june,rows):
    if rows.empty:
        return dict.fromkeys(TECH)
    data=june.loc[rows.index].copy()
    data["kasa_tipi"]=data.kasa_tipi.replace("-",np.nan)
    return configuration(data,None)


def damage_effect(june,prices,j):
    # Remove mean log-price differences between model/year/trim combinations.
    a=june.dropna(subset=DAMAGE).copy()
    a["logprice"]=np.log1p(prices.loc[a.index])
    a["distance"]=np.log1p(a.kilometre/10000)
    values=a[["distance",*DAMAGE,"logprice"]]
    group=pd.factorize(pd.MultiIndex.from_frame(j.loc[a.index,KEY]))[0]
    residual=values-values.groupby(group).transform("mean")
    model=Ridge(alpha=10,fit_intercept=False).fit(residual.drop(columns="logprice"),residual.logprice)
    return dict(slopes=dict(zip(DAMAGE,model.coef_[1:].tolist())),
                typical=a.groupby("yil")[DAMAGE].mean().to_dict())


def quote(*args,**kwargs):
    return quote_series(*args,**kwargs)[0]


def quote_series(ridge,cat,choice,reference,values,km,color,color_tr,city,factors,damage, *, distribution=None, palette=None):
    """December base + relative technical scenario, or a rebased June estimate."""
    requested=np.atleast_1d(km)
    if not len(requested) or not np.all((requested>=0)&(requested<=300000)):
        raise ValueError("Kilometre 0–300.000 aralığında olmalı.")
    distances=KM_GRID
    direct=choice.source=="dec"
    variant=None if choice.variant==UNKNOWN else choice.variant
    args=dict(brand=choice.brand_label,series=choice.series_label,variant=variant,
              year=choice.year,km=int(distances[0]),color=color_tr,seller=None)

    row=pd.DataFrame([[choice.brand,choice.model,choice.variant,choice.year,0,color,city]],columns=FIELDS)
    weights=np.ones(1)
    if color is None or city is None:
        fields=[k for k,v in (("color",color),("city",city)) if v is None]
        counts=distribution.groupby(fields,as_index=False)["count"].sum()
        weights=counts.pop("count").to_numpy()
        row=row.drop(columns=fields).merge(counts,how="cross")[FIELDS]
    # Ridge is additive on log(1+price). Its km slope at a fixed year
    # is shared by every city and colour. Avoid a large city x km cross join.
    def car_price(features):
        one=make_input(**args,fuel=features["yakit_tipi"],transmission=features["vites_tipi"],
                       body=features["kasa_tipi"],engine=features["motor_hacmi"],power=features["motor_gucu"])
        codes,unique=pd.factorize(row["color"],sort=False)
        cars=one.loc[one.index.repeat(len(unique)*len(distances))].reset_index(drop=True)
        cars["kilometre"]=np.repeat(distances,len(unique))
        if color is None:
            cars["renk"]=np.tile(unique.map(palette).to_numpy(),len(distances))
        return cat.predict(cars).reshape(len(distances),-1)[:,codes]

    ratio=1.
    tech=1.
    if direct:
        anchors=pd.concat([row.iloc[:1],row.iloc[:1].assign(km=300000)],ignore_index=True)
        start,end=np.log1p(ridge.predict(anchors))
        slope=(end-start)/300000
        base=np.expm1(np.log1p(ridge.predict(row))[None,:]+distances[:,None]*slope)
        # Only differences against an observed technical reference can be priced.
        original={k:reference[k] if values[k] is not None else None for k in TECH}
        scenario={k:values[k] if original[k] is not None else None for k in TECH}
        if scenario!=original:
            relative=car_price(scenario)/car_price(original)
            tech=np.clip(relative,.8,1.2)
    else:
        ratio=factors["brand"].get(choice.brand,factors["global_ratio"])
        base=car_price(values)*ratio
        # Ridge uses additive city coefficients on the log scale. Unseen label
        # is encoded as all zeros, giving the model's neutral city effect.
        neutral=row.assign(city="__neutral__")
        base=base*(1+ridge.predict(row))/(1+ridge.predict(neutral))
    if not np.isfinite(base*tech).all() or (base<=0).any():
        raise ValueError("Geçerli fiyat üretilemedi.")
    mean_base=np.average(base.reshape(len(distances),-1),axis=1,weights=weights)
    tech=np.average((base*tech).reshape(len(distances),-1),axis=1,weights=weights)/mean_base
    base=mean_base
    log_adjustment=0.
    for key in DAMAGE:
        value=values[key]
        if value is not None:
            if int(value)!=value or not 0<=value<=12:
                raise ValueError("Parça sayısı 0–12 aralığında olmalı.")
            typical=damage["typical"][key].get(int(choice.year),0)
            log_adjustment+=damage["slopes"][key]*(value-typical)
    if (values[DAMAGE[0]] or 0)+(values[DAMAGE[1]] or 0)>12:
        raise ValueError("Aynı parçayı iki kez sayma. Toplam en fazla 12 parça girilebilir.")
    factor=float(np.exp(log_adjustment))
    # Apply the constraint after all adjustments, including the technical ratio.
    raw=base*tech*factor
    final=mileage_curve(raw,requested,choice.get("observed_km",()))
    base_at=np.expm1(np.interp(requested,distances,np.log1p(base)))
    raw_at=np.expm1(np.interp(requested,distances,np.log1p(raw)))
    return [dict(price=float(p),base=float(b),period_ratio=ratio,technical=float(r/(b*factor)),damage=factor,
                 km_katsayisi=float(p/r),
                 method="Aralık ilanları" if direct else "Aralık düzeyine uyarlama")
            for p,b,r in zip(final,base_at,raw_at)]
