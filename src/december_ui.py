"""December price levels with technical information from the unified catalog."""
from hashlib import sha256
import joblib
import altair as alt
import pandas as pd
import streamlit as st
from src.analytics import summary, explain, bars, distribution, relationships, correlation, predictions, BLUE, TEAL, show
from src.december import R, TARGET, data, split
from src.inference import ROOT, load_json, number_tr as fmt
from src.unified_ui import CAT, prepare, estimate

COLORS=dict(zip("White|Gray|Black|Silver Gray|Blue|Red|Smoke Gray|Navy|Brown|Burgundy|Green|Beige|Yellow|Champagne|Orange|Turquoise|Purple|Pink".split("|"),
                "Beyaz|Gri|Siyah|Gümüş gri|Mavi|Kırmızı|Füme|Lacivert|Kahverengi|Bordo|Yeşil|Bej|Sarı|Şampanya|Turuncu|Turkuaz|Mor|Pembe".split("|")))


def brand_name(name):
    return {"bmw":"BMW","mini":"MINI","tofas":"Tofaş","mercedes":"Mercedes-Benz","citroen":"Citroën"}.get(name,name.title())


@st.cache_resource(show_spinner="Aralık ilanları hazırlanıyor…")
def assets(stamp,source_stamp,train_hash):
    d,_=data()
    train,test=split(d,42,.2)
    if sha256(train.index.to_numpy(dtype="<i8").tobytes()).hexdigest()!=train_hash:
        raise ValueError("Veri bölümü değişmiş")
    return joblib.load(TARGET),train,test


def catalog_view(menu):
    names=sorted(menu.brand_label.unique(),key=str.casefold)
    a,b=st.columns(2)
    brand=a.selectbox("Katalog markası",["Tümü",*names],key="catalog_brand")
    start,end=int(menu.year.min()),int(menu.year.max())
    lo,hi=b.slider("Katalog model yılı",start,end,(start,end),key="catalog_year")
    cars=menu[menu.year.between(lo,hi)]
    if brand!="Tümü":
        cars=cars[cars.brand_label==brand]
    if cars.empty:
        st.info("Bu marka için seçilen yıllarda kayıt yok. Yıl aralığını genişlet.")
        return
    direct=int(cars.source.eq("dec").sum())
    summary([("Marka",fmt(cars.brand.nunique()),f"{lo}–{hi} modeller"),
             ("Seri",fmt(cars.groupby(["brand","model"]).ngroups),"Markaya göre sayıldı"),
             ("Aralık kaydı",fmt(direct),"Doğrudan eşleşme"),
             ("Uyarlama",fmt(len(cars)-direct),"Haziran → Aralık")])
    sources={"dec":"Aralık kaydı","jun":"Dönem uyarlaması"}
    frame=cars.groupby(["year","source"]).size().reset_index(name="Seçenek")
    frame["Kaynak"]=frame.source.map(sources)
    chart=alt.Chart(frame).mark_bar().encode(
        x=alt.X("year:O",title="Model yılı",axis=alt.Axis(labelAngle=-45,labelOverlap=True)),
        y=alt.Y("Seçenek:Q",title="Donanım seçeneği",axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Kaynak:N",scale=alt.Scale(domain=list(sources.values()),range=[TEAL,BLUE]),
                        legend=alt.Legend(orient="top",title=None)),
        tooltip=[alt.Tooltip("year:O",title="Yıl"),"Kaynak:N","Seçenek:Q"])
    show(chart)
    explain(f"Seçimde {fmt(len(cars))} farklı marka, seri, yıl ve donanım birleşimi var. "
            "Her seçenek bir kez sayılır. Mavi bölümler, Haziran tahmininin Aralık fiyat düzeyine taşındığı seçenekleri gösterir.")
    with st.expander("Serilere göre fiyat kaynağı"):
        table=cars.groupby(["brand_label","series_label","source"]).size().unstack(fill_value=0)
        table=table.reindex(columns=list(sources),fill_value=0).rename(columns=sources)
        st.dataframe(table.rename_axis(["Marka","Seri"]).reset_index(),hide_index=True,width="stretch")


@st.fragment
def explore(train,s,menu):
    st.subheader("Veriyi keşfet · Aralık 2025")
    scope=st.radio("Veri kapsamı",["İlan fiyatları","Araç kataloğu"],horizontal=True,key="explore_scope")
    if scope=="Araç kataloğu":
        st.caption("Tüm markalarda fiyat kaynağını ve model yıllarını incele. Sütunlar katalog seçeneklerini sayar.")
        catalog_view(menu)
        return
    st.caption(f"Fiyat grafikleri {s['brands']} markanın Aralık eğitim ilanlarını kullanır. {menu.brand.nunique()} markanın tamamını Araç kataloğu bölümünde inceleyebilirsin.")
    summary([("Ham veri",fmt(s["raw"]),"Kaggle ilanları"),("Temiz kayıt",fmt(s["clean"]),"1980–2025"),
             ("Eğitim",fmt(s["train"]),"Grafiklerin kaynağı"),("Test",fmt(s["test"]),"Eğitimden ayrı")])
    with st.container(border=True,key="panel_explore"):
        choice=st.selectbox("İncelenecek grafik",["Fiyat dağılımı","Yıl, kilometre ve fiyat","Korelasyonlar","Şehirler","Renkler"],key="dec_graph")
        a,b=st.columns(2)
        brand=a.selectbox("Marka filtresi",[None]+sorted(train.brand.unique()),format_func=lambda v:brand_name(v) if v else "Tüm markalar",key="dec_filter")
        start,end=int(train.year.min()),int(train.year.max())
        lo,hi=b.slider("Model yılı aralığı",start,end,(start,end),key="dec_year_range")
        d=train[train.year.between(lo,hi)]
        if brand:
            d=d[d.brand==brand]
        if not d.empty:
            st.caption(f"{fmt(len(d))} eğitim ilanı · Ortanca fiyat {fmt(d.price.median())} TL · Ortanca kilometre {fmt(d.km.median())} km")
        frame=d.rename(columns=dict(year="yil",km="kilometre",price="fiyat"))
        if d.empty:
            st.info("Bu aralıkta ilan bulunamadı. Yıl filtresini genişlet.")
        elif choice=="Fiyat dağılımı":
            distribution(frame)
        elif choice=="Yıl, kilometre ve fiyat":
            relationships(frame)
        elif choice=="Korelasyonlar":
            correlation(frame)
        else:
            counts=(d.city if choice=="Şehirler" else d.color.map(COLORS)).value_counts()
            bars(counts.head(10),"İlan sayısı",BLUE)
            explain(f"En sık görülen kategori {counts.index[0]} ({fmt(counts.iloc[0])} ilan). En çok ilanı olan ilk 10 kategori gösterilir.")
    with st.expander("Veri temizliği ve kapsam"):
        st.write(f"{s['excluded']} kapsam dışı kayıt ve {s['duplicates']} tekrar çıkarıldı. Kaynakta 26 marka var. "
                 "Hedef TL cinsinden ilan fiyatı. Girdiler marka, seri, donanım, yıl, kilometre, renk ve ilan şehri.")
        st.dataframe(train.groupby("year").size().rename_axis("Model yılı").reset_index(name="Eğitim ilanı"),hide_index=True)


@st.fragment
def results(test,s):
    report=load_json("december/cv_evaluation.json")
    st.subheader(f"{report['model']} · Aralık 2025 test sonuçları")
    st.caption(f"{fmt(len(test))} ayrı test ilanı · {s['brands']} marka. Dönem uyarlaması, motor ve hasar senaryoları bu puanlara dahil değil.")
    stage=st.radio("Test sonuçlarında göster",["Kilometre düzeltmesi sonrası","Düzeltme öncesi"],
                   horizontal=True,key="result_stage")
    corrected=stage=="Kilometre düzeltmesi sonrası"
    m=report["overall"]["after" if corrected else "before"]
    summary([("MAE",fmt(m["mae"])+" TL","Ortalama mutlak hata"),("MAPE","%"+fmt(m["mape"],2),"Ortalama yüzdesel hata"),
             ("RMSE",fmt(m["rmse"])+" TL","Büyük hatalara duyarlı"),("R²",fmt(m["r2"],3),"Açıklanan değişkenlik payı")])
    explain(f"İlan ile tahmin arasındaki farkın mutlak değeri ortalama {fmt(m['mae'])} TL. "
            f"İlanların yarısında bu fark {fmt(m['median'])} TL veya altında. MAPE, ilan fiyatına göre ortalama hata yüzdesidir.")
    with st.expander("Katalog kontrolü · 23 Aralık 2026"):
        st.write("76 marka ve 537 seride 15.506 donanım seçeneği fiyat üretti. "
                 "12.550 donanımda 21.780 teknik seçenek denendi. Kalan 2.956 donanımda motor filtresi kapalıydı.")
        st.write("Beyaz renk ve İstanbul için 20.000–50.000 km arasında 11 noktada toplam 272.096 tahmin kontrol edildi. "
                 "Fiyatların tamamı pozitifti. Araç özellikleri sabitken kilometre arttığında fiyat yükselmedi.")
        st.caption("Bu kontrol uygulamanın çalışmasını sınar. İlan fiyatıyla karşılaştırma yalnızca yukarıdaki test kümesinde yapıldı.")
    with st.container(border=True,key="panel_mileage"):
        st.markdown("### Kilometre düzeltmesi hatayı nasıl etkiledi?")
        audit=load_json("december/cv_unified.json")
        cases={"Tüm test ilanları":report["overall"],"2021–2025":report["recent"],
               "2025":report["year_2025"],"Eğitimde aynı donanım ve yıl":report["seen"],
               "Önceki Ridge (α = 5)":report["previous_pair"],
               "Haziran uyarlaması · ayrı deney":audit["km_pair"]}
        case=st.selectbox("Karşılaştırılacak grup",list(cases),key="km_audit")
        pair=cases[case]
        before,after=pair["before"],pair["after"]
        def change(metric):
            diff=after[metric]-before[metric]
            if abs(diff)<.005:
                return "kuruş hassasiyetinde aynı kaldı"
            return f"{fmt(abs(diff),2)} TL " + ("azaldı" if diff<0 else "arttı")
        explain(f"Bu grupta MAE {change('mae')}, RMSE {change('rmse')}. "
                "RMSE büyük hatalara daha fazla ağırlık verir.")
        rows=[]
        for label,k,digits in [("MAE (TL)","mae",2),("MAPE (%)","mape",5),("RMSE (TL)","rmse",2),("R²","r2",6)]:
            rows.append([label,fmt(before[k],digits),fmt(after[k],digits),fmt(after[k]-before[k],digits)])
        st.dataframe(pd.DataFrame(rows,columns=["Ölçüt","Önce","Sonra","Fark"]),hide_index=True,width="stretch")
        st.write(f"Aynı {fmt(pair['n'])} ilanda mutlak hata {fmt(pair['improved'])} kez azaldı, "
                 f"{fmt(pair['worse'])} kez arttı ve {fmt(pair['tied'])} kez aynı kaldı.")
        st.caption("Fark, yuvarlama öncesinde hesaplanır. MAPE farkı yüzde puanıdır. MAE, MAPE ve RMSE için düşüş, R² için artış daha iyidir. Yarım kuruşa kadar fark eşit sayılır.")
        if case.startswith("Haziran"):
            st.caption("Ortak 24 markada Haziran tahminini dönem ve şehir etkileriyle Aralık düzeyine taşıdık. Bu deney 50 ek markanın hatasını ölçmez.")
            iso=audit["isotonic_only"]
            st.caption(f"Yalnızca ara değer hesabıyla MAE {fmt(iso['before']['mae'],2)} TL. İzotonik kısıt eklendiğinde {fmt(iso['after']['mae'],2)} TL.")
        else:
            st.caption("İlandaki renk ve şehir sabit. Motor ve hasar etkileri eklenmedi. Eğitimde aynı donanım ve yıl yoksa kilometre noktaları eşit ağırlıklı.")
        st.caption("Kilometre eğrisi sabit araçta fiyatın artmasını engeller. Gerçek ilan fiyatına yaklaşma garantisi vermez.")
    with st.expander("Dönem uyarlaması nasıl kontrol edildi?"):
        st.write(f"Ortak {audit['audit_brands']} markada {fmt(audit['audit_n'])} ilanı karşılaştırdık. Birebir kilometre eşleşmelerini çıkardık. "
                 f"Ham Haziran MAE değeri {fmt(audit['raw']['mae'])} TL. Dönem ve şehir uyarlamasıyla {fmt(audit['brand_adjusted']['mae'])} TL.")
    with st.expander("Önceki emsal havuzuyla ortak ilanlar"):
        audit=load_json("december/cv_prior_audit.json")["unused"]
        st.write(f"Testteki {fmt(audit['n'])} ilan önceki Aralık emsalleriyle marka, seri, donanım, yıl ve kilometre açısından eşleşmedi. "
                 f"Bu alt grupta ortalama hata {fmt(audit['mae'])} TL. Araçların fiziksel kimliği doğrulanamıyor.")
    with st.container(border=True,key="panel_compare"):
        st.markdown("### Üç katlı grup çapraz doğrulaması")
        scores=pd.read_csv(R/"cv_results.csv")
        st.caption(f"{fmt(s['train'])} eğitim ilanı · {len(scores)} ayar · 3 kat. Her grup bir kez doğrulamada yer aldı. Test ilanları seçimde kullanılmadı.")
        st.caption("Test kümesi önceki deneyde de değerlendirildi. Sonuçlar aynı dönemdeki karşılaştırmayı gösterir.")
        measure=st.radio("Doğrulama ölçütü",["MAE","RMSE","MAPE","R²"],horizontal=True)
        key={"MAE":"mae","RMSE":"rmse","MAPE":"mape","R²":"r2"}[measure]
        scores["Ayar"]=scores.model+" · "+scores.param.map(lambda v:f"{v:g}".replace(".",","))
        unit="TL" if key in ("mae","rmse") else ("%" if key=="mape" else "")
        bars(scores.set_index("Ayar")[key],measure+" "+unit,unit=unit,decimals=3 if key=="r2" else 2 if unit=="%" else 0)
        explain(f"En düşük ortalama MAE değeri {fmt(s['winner']['mae'])} TL. Kazanan {report['model']} (α = {fmt(s['winner']['param'],1)}). "
                "Sayılar Ridge için ceza katsayısı, Extra Trees için yaprak başına en az örnek ve CatBoost için ağaç sayısıdır.")
        with st.expander("Tüm doğrulama puanları"):
            st.dataframe(scores[["Ayar","mae","std_mae","rmse","r2","mape"]].rename(columns=dict(mae="MAE (TL)",std_mae="Katlar arası std. (TL)",rmse="RMSE (TL)",r2="R²",mape="MAPE (%)")),hide_index=True)
    saved=pd.read_csv(R/"cv_predictions.csv").set_index("row")
    p=saved["corrected" if corrected else "prediction"]
    assert p.index.equals(test.index)
    out=test.rename(columns=dict(year="yil",brand="marka",model="seri",price="actual_price"))
    out=out.assign(predicted_price=p,absolute_error=abs(out.actual_price-p))
    with st.container(border=True,key="panel_recent"):
        st.markdown("### Model yılına göre hata")
        st.caption(stage)
        start,end=int(out.yil.min()),int(out.yil.max())
        lo,hi=st.slider("Testteki model yılları",start,end,(start,end),key="result_years")
        group=out[out.yil.between(lo,hi)]
        if group.empty:
            st.info("Bu yıllarda test ilanı yok. Yıl aralığını genişlet.")
        else:
            years=group.groupby("yil").absolute_error.agg(["size","mean"]).reset_index()
            years["Hata"]=years["mean"].map(lambda x:fmt(x)+" TL")
            show(alt.Chart(years).mark_bar(color=BLUE).encode(
                x=alt.X("yil:O",title="Model yılı",axis=alt.Axis(labelAngle=-45,labelOverlap=True)),
                y=alt.Y("mean:Q",title="Ortalama mutlak hata (TL)",axis=alt.Axis(format="~s")),
                tooltip=[alt.Tooltip("yil:O",title="Yıl"),alt.Tooltip("size:Q",title="İlan"),"Hata:N"]))
            mape=(group.absolute_error/group.actual_price).mean()*100
            explain(f"{fmt(len(group))} test ilanında ortalama mutlak hata {fmt(group.absolute_error.mean())} TL, "
                    f"ortalama yüzdesel hata %{fmt(mape,2)}. Az ilanlı yıllarda tek bir büyük hata ortalamayı etkileyebilir. "
                    "Yıl filtresi yalnızca bu grafiği ve altındaki özeti değiştirir.")
    with st.container(border=True,key="panel_examples"):
        st.markdown("### İlan ve tahmin karşılaştırması")
        if st.toggle("Test grafiğini ve araç örneklerini aç",key="dec_examples"):
            st.caption(stage)
            predictions(out)


def render_december():
    try:
        s=load_json("december/cv_selection.json")
        path=ROOT/"data/raw/turkey_used_cars.csv"
        model,train,test=assets(TARGET.stat().st_mtime_ns,path.stat().st_mtime_ns,s["train_hash"])
        bundle=prepare(train,path.stat().st_mtime_ns,(ROOT/"data/raw/car_price_prediction.csv").stat().st_mtime_ns,
                       CAT.stat().st_mtime_ns,(ROOT/"reports/split_manifest.json").stat().st_mtime_ns)
    except (OSError,ValueError):
        st.error("İki veri kaynağını ve model dosyalarını kontrol et. README’deki indirme ve model kurulum adımlarını tamamla.")
        return
    tabs=st.tabs(["Fiyat tahmini","Veriyi keşfet","Model sonuçları","Proje"])
    with tabs[0]:
        estimate(model,train,bundle,COLORS)
    with tabs[1]:
        explore(train,s,bundle[2])
    with tabs[2]:
        results(test,s)
    with tabs[3]:
        st.subheader("OtoTahmin · Aralık 2025")
        st.markdown("[Kaggle · Turkey Used Cars Marketplace December 2025 · eyupyilmazx](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025)")
        st.write("CC0 etiketli veri setinde 26 marka bulunuyor. Temel Ridge modeli Aralık ilanlarıyla eğitildi. Aynı marka, seri, donanım, yıl ve kilometreye sahip kayıtlar tek grupta tutuldu.")
        st.markdown("[Kaggle · Mehmet Tanrıverdi · Türkiye araç ilanları · Haziran 2025](https://www.kaggle.com/datasets/mehmettanriverdi/used-car-prices-dataset-turkey-arabam-com)")
        st.write("Teknik bilgiler ve CatBoost modeli Haziran eğitim verisinden gelir. Aralık fiyatlarının bulunmadığı 50 ek marka için eşleşen grupların genel fiyat oranı kullanılır. Marka bazında doğrulama yapılamaz.")
        st.write("Aralık kayıtlarının bir bölümü önceki Haziran projesinde emsal olarak kullanılmıştı. Aralık modelleri sıfırdan eğitildi. Sonuçlar 2026 fiyatlarını ölçmez.")
        st.markdown("[GitHub · ototahmin](https://github.com/batuhancelenkk/ototahmin)")
    st.html('<div class="footer">OtoTahmin · Türkiye · Aralık 2025 ilanları · Makine öğrenmesi dönem projesi</div>')

