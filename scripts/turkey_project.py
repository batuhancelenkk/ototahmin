"""Reproduce Turkey EDA, training, tuning and independent final evaluation."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, RandomizedSearchCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import read_raw, eligible_rows, group_keys, load_split
from src.preprocessing import RAW_COLUMNS, NUMERIC_COLUMNS, CATEGORY_COLUMNS, make_model_pipeline

R = ROOT / "reports"
DESCRIPTIONS = {
    "id": ("İlan kimliği; model girdisi değildir", "Kimlik"), "marka": ("Araç markası", "Kategori"),
    "seri": ("Araç serisi", "Kategori"), "model": ("Model / donanım", "Kategori"),
    "yil": ("Model yılı", "Yıl"), "kilometre": ("Toplam gidilen yol", "km"),
    "vites_tipi": ("Vites türü", "Kategori"), "yakit_tipi": ("Yakıt türü", "Kategori"),
    "kasa_tipi": ("Gövde tipi", "Kategori"), "renk": ("Dış renk", "Kategori"),
    "motor_hacmi": ("Motor hacmi", "cm³"), "motor_gucu": ("Motor gücü", "hp"),
    "degisen_sayisi": ("Değişen parça sayısı", "Adet"), "boyali_sayisi": ("Boyalı parça sayısı", "Adet"),
    "kimden": ("Satıcı türü", "Kategori"), "fiyat": ("İlan fiyatı; hedef", "TL"),
}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)) + "\n", encoding="utf-8")


def metrics(y, prediction):
    return {"mae": float(mean_absolute_error(y, prediction)), "rmse": float(root_mean_squared_error(y, prediction)), "r2": float(r2_score(y, prediction))}


def save_fig(name):
    plt.tight_layout()
    plt.savefig(R / "figures" / name, dpi=140, bbox_inches="tight")
    plt.close()


def prepare():
    R.mkdir(exist_ok=True)
    (R / "figures").mkdir(exist_ok=True)
    raw = read_raw()
    eligible = eligible_rows(raw)
    groups = pd.factorize(group_keys(eligible))[0]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(eligible, groups=groups))
    train = eligible.iloc[tr]
    source = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    dump(R / "source_copy.json", source)
    manifest = {"source_sha256": source["sha256"], "strategy": "grouped-inputs-after-fixed-scope-and-dedup", "random_state": 42,
                "train_indices": train.index.tolist(), "test_indices": eligible.iloc[te].index.tolist(),
                "scope": {"year": [1980, 2025], "max_km": 1000000, "max_price_try": 100000000}}
    target = R / "split_manifest.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("Existing split cannot be overwritten.")
    dump(target, manifest)
    dictionary = pd.DataFrame([{"column": c, "description": DESCRIPTIONS[c][0], "unit": DESCRIPTIONS[c][1],
                                "missing": int(raw[c].isna().sum()), "dtype": str(raw[c].dtype), "unique": raw[c].nunique()} for c in raw])
    dictionary.to_csv(R / "data_dictionary.csv", index=False, encoding="utf-8-sig")
    scope_mask = raw[["marka", "seri", "yil", "kilometre", "fiyat"]].notna().all(axis=1)
    scope_mask &= raw.yil.between(1980, 2025) & raw.yil.mod(1).eq(0) & raw.kilometre.between(0, 1000000) & raw.fiyat.between(1,100000000)
    summary = {"raw_rows": len(raw), "columns": len(raw.columns), "unique_rows": len(eligible),
               "exact_duplicate_excess": int(raw.drop(columns="id").duplicated().sum()),
               "scope_excluded_rows": int((~scope_mask).sum()), "duplicates_removed_in_scope": int(scope_mask.sum()-len(eligible)),
               "rows_with_any_missing": int(raw.isna().any(axis=1).sum()), "missing_by_column": raw.isna().sum().to_dict(),
               "train_rows": len(tr), "test_rows": len(te), "year_range_raw": [int(raw.yil.min()),int(raw.yil.max())],
               "year_range_supported": [1980,2025], "newer_than_2020_raw": int((raw.yil>2020).sum()),
               "year_counts": {str(int(k)):int(v) for k,v in raw.yil.value_counts().sort_index().items()},
               "currency": "TRY", "collection_period": "2025-06", "test_prices_used_for_eda": False}
    dump(R / "eda_summary.json", summary)
    train[NUMERIC_COLUMNS+["fiyat"]].describe().to_csv(R / "training_numeric_summary.csv", encoding="utf-8-sig")
    options = {"brands": sorted(train.marka.unique().tolist()), "series": {}, "models": {},
               "categories": {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORY_COLUMNS if c not in ["marka","seri","model"]}}
    for brand, frame in train.groupby("marka"):
        options["series"][brand] = sorted(frame.seri.dropna().unique().tolist())
        for series, subset in frame.groupby("seri"):
            options["models"][f"{brand}|{series}"] = sorted(subset.model.dropna().unique().tolist())
    dump(R / "form_options.json", options)
    plt.style.use("seaborn-v0_8-whitegrid")
    missing = raw.isna().sum(); missing=missing[missing>0].sort_values()
    plt.figure(figsize=(9,5));plt.barh(missing.index,missing,color="#147d75");plt.title("Ham veride eksik alanlar");plt.xlabel("Kayıt sayısı");save_fig("01_missing_values.png")
    plt.figure(figsize=(8,4));plt.bar(["Kapsamda tekil", "Kapsam dışı / eksik", "Kapsam içi tekrar"],[len(eligible),summary["scope_excluded_rows"],summary["duplicates_removed_in_scope"]],color=["#147d75","#da9d4f","#879899"]);plt.ylabel("Kayıt sayısı");save_fig("02_duplicates.png")
    fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].hist(train.fiyat,bins=60,color="#147d75");axes[0].set(xlabel="İlan fiyatı (TL)",ylabel="Kayıt");axes[1].hist(np.log10(train.fiyat),bins=45,color="#da9d4f");axes[1].set(xlabel="log10(fiyat)",ylabel="Kayıt");fig.suptitle("Fiyat dağılımı — yalnızca eğitim verisi");save_fig("03_price_distribution.png")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,col in zip(axes,["yakit_tipi","vites_tipi"]):
        counts=train[col].value_counts().sort_values();ax.barh(counts.index,counts,color="#147d75");ax.set_title(col)
    fig.suptitle("Yakıt / vites — yalnızca eğitim verisi");save_fig("04_categories.png")
    fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].scatter(train.yil,train.fiyat,s=3,alpha=.12);axes[0].set(xlabel="Model yılı",ylabel="Fiyat (TL)",yscale="log");axes[1].scatter(train.kilometre,train.fiyat,s=3,alpha=.12);axes[1].set(xlabel="Kilometre",ylabel="Fiyat (TL)",yscale="log");fig.suptitle("Eğitim verisi; ilişki nedensellik değildir");save_fig("05_price_relationships.png")
    import seaborn as sns
    plt.figure(figsize=(9,7));sns.heatmap(train[NUMERIC_COLUMNS+["fiyat"]].corr(method="spearman"),annot=True,fmt=".2f",vmin=-1,vmax=1,cmap="vlag");plt.title("Spearman — yalnızca eğitim verisi");save_fig("06_correlations.png")
    rows="\n".join(f"| {r.column} | {r.description} | {r.unit} | {r.missing} |" for r in dictionary.itertuples())
    (R / "veri_analizi.md").write_text(f"""# Türkiye ilanları — veri analizi

Kaynak: [{source['title']}]({source['dataset_url']}). Toplanma dönemi: Haziran 2025;
hedef `fiyat`, para birimi TL. İlan fiyatıdır; gerçekleşmiş satış tutarı değildir.
50.755 ham kayıt, 16 sütun. Ham model yılı 1951–2025; 2020 sonrası {summary['newer_than_2020_raw']} kayıt.

Kullanım kapsamı testten önce sabitlendi: 1980–2025, 0–1.000.000 km, 0'dan büyük
ve en fazla 100.000.000 TL. Marka, seri, yıl, km ve hedef eksik olanlar dışarıda.
Kapsam dışı/eksik: {summary['scope_excluded_rows']}; kapsam içindeki fazla birebir
tekrar: {summary['duplicates_removed_in_scope']}. Kimlik tekrar kontrolünde/girdilerde kullanılmadı.
Bu filtreler tüm dışlanan ilanların yanlış olduğu iddiası değildir; klasik ve
kapsam dışı araçları fiyatlandırmıyoruz. Kalan {len(eligible)} kayıttan eğitim
{len(tr)}, test {len(te)}. Aynı bütün girdiler iki tarafa da düşmez; aynı fiziksel
aracı yakaladığımız garanti değildir. Fiyat grafikleri yalnızca eğitimdendir.

| Sütun | Açıklama | Birim | Eksik |
| --- | --- | --- | ---: |
{rows}

![Eksikler](figures/01_missing_values.png)
![Temizleme](figures/02_duplicates.png)
![Fiyat](figures/03_price_distribution.png)
![Kategoriler](figures/04_categories.png)
![İlişkiler](figures/05_price_relationships.png)
![Korelasyon](figures/06_correlations.png)

Kategorilerde çok sayıda seri/donanım var. Nadir kategoriler eğitim katında
gruplanacak. Değişen/boyalı parça sayılarında bilinmiyor ile 0 (yok) ayrıdır.
Motor hacmi cm³, güç hp; eski dosyanın bhp/verimlilik/sahiplik alanları kullanılmaz.
Eksik doldurma, ölçekleme ve kategori gruplama yalnızca eğitim katında öğrenilir.
Kaynak lisans etiketi CC0 iken alt başlık non-commercial use diyor; eğitim amaçlı
kullanım ve kaynak atfı korunur, ham veri GitHub'da yeniden dağıtılmaz.
""",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def train():
    if (R / "model_selection.json").exists():
        raise RuntimeError("Selection already frozen for this dataset.")
    X,_,y,_,groups=load_split()
    cv=list(GroupKFold(n_splits=3).split(X,y,groups))
    dump(R / "cv_manifest.json",{"n_splits":3,"source_split_sha256":hashlib.sha256((R/'split_manifest.json').read_bytes()).hexdigest(),"folds":[{"fit_original_indices":X.index[a].tolist(),"validation_original_indices":X.index[b].tolist()} for a,b in cv]})
    constructors={"Ridge":(Ridge(alpha=10),True),"Random Forest":(RandomForestRegressor(n_estimators=80,max_depth=20,min_samples_leaf=2,max_features=.7,random_state=42,n_jobs=1),False),"Gradient Boosting":(GradientBoostingRegressor(n_estimators=100,max_depth=3,random_state=42),False)}
    records=[]; fold_rows=[]; configs={}
    for name,(est,scale) in constructors.items():
        print(f"BASELINE {name}",flush=True)
        template=make_model_pipeline(est,scale);oof=np.full(len(X),np.nan)
        for fold,(a,b) in enumerate(cv,1):
            assert not(set(groups[a])&set(groups[b]))
            fitted=clone(template).fit(X.iloc[a],y.iloc[a]);p=fitted.predict(X.iloc[b]);assert np.isfinite(p).all();oof[b]=p
            fold_rows.append({"model":name,"fold":fold,**metrics(y.iloc[b],p)})
            print(f"  fold {fold}: MAE={mean_absolute_error(y.iloc[b],p):,.0f}",flush=True)
        rows=[r for r in fold_rows if r['model']==name]
        slug=name.lower().replace(' ','_');path=ROOT/f"models/baseline_{slug}.joblib"
        joblib.dump(clone(template).fit(X,y),path)
        records.append({"model":name,"stage":"baseline","cv_mae":np.mean([r['mae'] for r in rows]),"cv_rmse":np.mean([r['rmse'] for r in rows]),"cv_r2":np.mean([r['r2'] for r in rows]),"artifact":path.relative_to(ROOT).as_posix(),"params":est.get_params(),"scale_numeric":scale})
        configs[name]={'parameters':est.get_params(),'scale_numeric':scale}
    reference=[]
    for a,b in cv: reference.append(metrics(y.iloc[b],np.full(len(b),y.iloc[a].median())))
    dump(R/'median_reference_cv.json',{k:np.mean([r[k] for r in reference]) for k in reference[0]})
    pd.DataFrame(fold_rows).to_csv(R/'baseline_cv_folds.csv',index=False)
    pd.DataFrame(records).to_csv(R/'baseline_comparison.csv',index=False)
    scoring={"mae":"neg_mean_absolute_error","rmse":"neg_root_mean_squared_error","r2":"r2"}
    search_logs={}
    for name,(est,scale) in constructors.items():
        common=dict(cv=cv,scoring=scoring,refit='mae',n_jobs=1,error_score='raise',verbose=2,return_train_score=True)
        prefix='model__regressor__'
        if name=='Ridge':
            search=GridSearchCV(make_model_pipeline(est,scale),{prefix+'alpha':[.1,1,10,100,1000,10000]},**common)
        else:
            space=({prefix+'n_estimators':[60,100],prefix+'max_depth':[12,20,None],prefix+'min_samples_leaf':[1,3],prefix+'max_features':[.7,1.]} if name=='Random Forest' else {prefix+'n_estimators':[80,150],prefix+'max_depth':[2,3,4],prefix+'learning_rate':[.05,.1],prefix+'min_samples_leaf':[3,10]})
            search=RandomizedSearchCV(make_model_pipeline(est,scale),space,n_iter=6,random_state=42,**common)
        print(f"SEARCH {name}: 6 candidates x 3 folds",flush=True)
        search.fit(X,y)
        slug=name.lower().replace(' ','_');result=pd.DataFrame(search.cv_results_);result.to_csv(R/f'search_{slug}.csv',index=False)
        i=search.best_index_;path=ROOT/f'models/tuned_{slug}.joblib';joblib.dump(search.best_estimator_,path)
        record={"model":name,"stage":"tuned","cv_mae":-float(result.loc[i,'mean_test_mae']),"cv_rmse":-float(result.loc[i,'mean_test_rmse']),"cv_r2":float(result.loc[i,'mean_test_r2']),"artifact":path.relative_to(ROOT).as_posix(),"params":search.best_estimator_.named_steps['model'].regressor_.get_params(),"scale_numeric":scale}
        records.append(record);search_logs[name]={'method':type(search).__name__,'best_params':search.best_params_,'candidates':len(result),'space':search.param_grid if name=='Ridge' else search.param_distributions}
        print(f"BEST {name}: MAE={record['cv_mae']:,.0f}",flush=True)
    records.sort(key=lambda r:r['cv_mae']);winner=records[0]
    model=joblib.load(ROOT/winner['artifact']);joblib.dump(model,ROOT/'models/final_model.joblib')
    pd.DataFrame(records).to_csv(R/'tuning_comparison.csv',index=False)
    dump(R/'model_selection.json',{'winner':winner,'comparison':records,'searches':search_logs,'total_candidates':18,'total_cv_fits':54,'test_used_for_selection':False,'model_path':'models/final_model.joblib','model_sha256':hashlib.sha256((ROOT/'models/final_model.joblib').read_bytes()).hexdigest(),'source_sha256':json.loads((ROOT/'data/source.json').read_text())['sha256'],'versions':{p:version(p) for p in ['scikit-learn','numpy','pandas','joblib']}})
    print(f"SELECTION FROZEN: {winner['model']} / {winner['stage']}",flush=True)


def evaluate():
    if (R/'final_evaluation.json').exists():raise RuntimeError('Test already evaluated; no retuning.')
    selection=json.loads((R/'model_selection.json').read_text(encoding='utf-8'))
    path=ROOT/selection['model_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==selection['model_sha256']
    model=joblib.load(path);X,Xtest,y,ytest,_=load_split();p=model.predict(Xtest)
    assert np.isfinite(p).all()
    result={'model':selection['winner']['model'],'train_rows':len(X),'test_rows':len(Xtest),'test_metrics':metrics(ytest,p),'median_reference_test_metrics':metrics(ytest,np.full(len(ytest),y.median())),'currency':'TRY','collection_period':'2025-06','negative_test_predictions':int((p<0).sum()),'model_sha256':selection['model_sha256'],'selection_frozen_before_test':True}
    dump(R/'final_evaluation.json',result)
    errors=Xtest.copy();errors['original_row_index']=Xtest.index;errors['actual_price']=ytest;errors['predicted_price']=p;errors['absolute_error']=np.abs(ytest-p)
    errors.to_csv(R/'final_test_predictions.csv',index=False,encoding='utf-8-sig');errors.nlargest(15,'absolute_error').to_csv(R/'largest_test_errors.csv',index=False,encoding='utf-8-sig')
    segment=[]
    errors['year_segment']=np.where(errors.yil>2020,'2021–2025','1980–2020')
    for col in ['year_segment','vites_tipi','yakit_tipi']:
        for category,group in errors.groupby(col):segment.append({'dimension':col,'category':category,'count':len(group),'mae':group.absolute_error.mean()})
    pd.DataFrame(segment).to_csv(R/'test_error_segments.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].scatter(ytest,p,s=5,alpha=.25);limits=[min(ytest.min(),p.min()),max(ytest.max(),p.max())];axes[0].plot(limits,limits,'--');axes[0].set(xlabel='Gerçek ilan fiyatı (TL)',ylabel='Tahmin (TL)');axes[1].scatter(p,ytest-p,s=5,alpha=.25);axes[1].axhline(0,linestyle='--');axes[1].set(xlabel='Tahmin (TL)',ylabel='Gerçek − tahmin');save_fig('08_final_test.png')
    comparison=pd.read_csv(R/'tuning_comparison.csv');table='\n'.join(f"| {r.model} | {r.stage} | {r.cv_mae:,.0f} | {r.cv_rmse:,.0f} | {r.cv_r2:.3f} |" for r in comparison.itertuples())
    (R/'optimizasyon.md').write_text(f"""# Türkiye veri seti — eğitim, optimizasyon ve son test

Üç algoritma: Ridge, Random Forest, Gradient Boosting. Hedefte log1p dönüşümü
test görülmeden sabitlendi; ters dönüşümle bütün hatalar TL cinsindendir. Log
hedef, ortalama TL hatasını doğrudan en aza indirmez; iyimser fiyat/başarı garantisi yoktur.
Tüm {len(X)} eğitim kaydı kullanıldı. Aynı üç GroupKFold bölmesiyle ilk modeller
ve 18 ayar adayı (54 CV eğitimi) karşılaştırıldı. Yeni veri eski veriden yaklaşık
altı kat büyük olduğu için üç kat seçildi; bu deneyin sayıları eski beş katlı
deneyle doğrudan kıyaslanmaz. Nested CV yapılmadı. Arama bütçesi sınırlıdır.

| Model | Aşama | CV MAE (TL) | CV RMSE (TL) | CV R² |
| --- | --- | ---: | ---: | ---: |
{table}

Seçilen: **{result['model']} ({selection['winner']['stage']})**. Yalnızca eğitim
CV MAE'siyle seçildi ve testten önce model özetiyle kaydedildi.
Son test n={len(Xtest)}: MAE **{result['test_metrics']['mae']:,.0f} TL**, RMSE
**{result['test_metrics']['rmse']:,.0f} TL**, R² **{result['test_metrics']['r2']:.3f}**.
Ortanca referans test MAE: {result['median_reference_test_metrics']['mae']:,.0f} TL.
Negatif tahmin: {result['negative_test_predictions']}. R² doğruluk yüzdesi değildir.

![Son test](figures/08_final_test.png)

2021–2025 ve eski araçlar ile yakıt/vites grupları `test_error_segments.csv`
içinde örnek sayılarıyla verilir. Nadir gruplar için genelleme zayıftır. Yüksek
fiyatlı araçlarda mutlak hata büyüyebilir; segment farkı nedensellik değildir.
Test sonucuna göre yeniden ayar seçilmedi. Test seti güncel piyasa veya ileri
tarih testi değil, aynı dönem ilanlarından ayrılmış gruplu bir testtir.
Fiyatlar Haziran 2025 ilan fiyatıdır; güncel/gerçekleşmiş satış fiyatı değildir.

Ön işleme: eğitim ortancası + eksiklik göstergeleri, kategorik `unknown`, eğitimde
10'dan az görülen kategorileri gruplama ve alan başına en fazla 64 kategori,
Ridge'de sayısal ölçekleme. Seri/model ilk sürümden farklı olarak kullanılıyor.
`id` ve `fiyat` girdiye girmez. Birimler kaynakta zaten sayısal cm³/hp/km'dir.
Eksik parça bilgisi 0 (yok) ile karıştırılmaz. Bütün dönüşümler CV katında öğrenilir.

`models/final_model.joblib` ön işleme ve hedef ters dönüşümünü içerir.
Ayarlar/sürümler: `model_selection.json`; tüm arama adayları `search_*.csv`.
Eski deney: `archive/cardekho_v1/`. Eski modeller `models/archive_cardekho_v1/`.
""",encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['prepare','train','evaluate'],required=True)
    args=parser.parse_args();{'prepare':prepare,'train':train,'evaluate':evaluate}[args.phase]()
