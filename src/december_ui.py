"""December price levels with technical information from the unified catalog."""
from hashlib import sha256
import joblib
import pandas as pd
import streamlit as st
from src.analytics import summary, explain, bars, distribution, relationships, correlation, predictions, BLUE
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


@st.fragment
def explore(train,s,menu):
    st.subheader("Aralık 2025 · Türkiye ilanları")
    st.caption("76 marka seçilebilir. Aşağıdaki ilan grafikleri yalnızca Aralık kaynağındaki 26 markayı kapsar.")
    with st.expander("76 markanın veri kapsamı"):
        brands=menu.groupby("brand_label").source.apply(lambda v:"Aralık + uyarlama" if "dec" in set(v) else "Yalnız uyarlama")
        st.dataframe(brands.rename_axis("Marka").reset_index(name="Kaynak"),hide_index=True,width="stretch")
    summary([("Ham veri",fmt(s["raw"]),"Kaggle ilanları"),("Temiz kayıt",fmt(s["clean"]),"1980–2025"),
             ("Eğitim",fmt(s["train"]),"Grafiklerin kaynağı"),("Test",fmt(s["test"]),"Eğitimden ayrı")])
    with st.container(border=True,key="panel_explore"):
        choice=st.selectbox("İncelenecek grafik",["Fiyat dağılımı","Yıl, kilometre ve fiyat","Korelasyonlar","Şehirler","Renkler"],key="dec_graph")
        a,b=st.columns(2)
        brand=a.selectbox("Marka filtresi",[None]+sorted(train.brand.unique()),format_func=lambda v:brand_name(v) if v else "Tüm markalar",key="dec_filter")
        lo,hi=b.slider("Model yılı aralığı",1980,2025,(1980,2025),key="dec_year_range")
        d=train[train.year.between(lo,hi)]
        if brand:
            d=d[d.brand==brand]
        st.caption(f"{fmt(len(d))} eğitim ilanı · Ayrıntılar için grafiğin üzerine gel.")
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
    st.subheader(f"{report['model']} · Aralık 2025 temel modeli")
    st.info("Puanlar 26 markalı Aralık temel modelini ölçer. Dönem uyarlaması, teknik düzeltmeler ve kilometre eğrisi bu puanlara dahil değildir.")
    st.caption(f"Model seçiminden ayrı tutulan {fmt(len(test))} Aralık ilanı. Haziran sonuçları farklı bir piyasayı ve kapsamı ölçer.")
    m=report["overall"]["before"]
    summary([("MAE",fmt(m["mae"])+" TL","Ortalama mutlak hata"),("MAPE","%"+fmt(m["mape"],2),"Ortalama yüzdesel hata"),
             ("RMSE",fmt(m["rmse"])+" TL","Büyük hatalara duyarlı"),("R²",fmt(m["r2"],3),"Açıklanan değişkenlik payı")])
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
    p=pd.read_csv(R/"cv_predictions.csv").set_index("row").prediction
    assert p.index.equals(test.index)
    out=test.rename(columns=dict(year="yil",brand="marka",model="seri",price="actual_price"))
    out=out.assign(predicted_price=p,absolute_error=abs(out.actual_price-p))
    with st.container(border=True,key="panel_recent"):
        st.markdown("### Model yılına göre hata · Düzeltme öncesi")
        recent=report["recent"]["before"]
        st.write(f"2021–2025 grubunda **{fmt(report['recent']['n'])}** test ilanı var. Ortalama hata **{fmt(recent['mae'])} TL**, ortalama yüzdesel hata **%{fmt(recent['mape'],2)}**.")
        years=out[out.yil>=2021].groupby("yil").absolute_error.agg(["size","mean"])
        years.index=years.index.astype(str)+" ("+years["size"].map(fmt)+")"
        bars(years["mean"],"Ortalama mutlak hata (TL)",BLUE,"TL")
        explain("Parantez içinde test ilanı sayısı yer alır. Grup ortalaması tek bir araç için hata sınırı vermez.")
    with st.container(border=True,key="panel_examples"):
        st.markdown("### İlan ve tahmin karşılaştırması")
        if st.toggle("Test grafiğini ve araç örneklerini aç",key="dec_examples"):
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

