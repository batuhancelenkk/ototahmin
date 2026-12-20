"""Interactive charts for the fixed training split and saved evaluation."""
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.data import load_split
from src.inference import ROOT, load_json, number_tr as fmt

TEAL, BLUE, GOLD = "#087e77", "#4072ae", "#d97635"
FIELDS = dict(marka="Marka", seri="Seri", model="Donanım", yil="Yıl", kilometre="Km",
              vites_tipi="Vites", yakit_tipi="Yakıt", kasa_tipi="Gövde", renk="Renk",
              motor_hacmi="Hacim", motor_gucu="Güç", degisen_sayisi="Değişen",
              boyali_sayisi="Boyalı", kimden="Satıcı", fiyat="Fiyat")
MISSING = "Eksik değerler"


def summary(cards):
    items = "".join(f"<div><small>{escape(title)}</small><strong>{escape(value)}</strong>"
                    f"<span>{escape(note)}</span></div>" for title, value, note in cards)
    st.html(f'<div class="facts">{items}</div>')


def explain(text):
    st.html(f'<div class="interpret">{escape(text)}</div>')


def show(chart, height=290):
    chart = chart.properties(height=height).configure_view(stroke=None).configure_axis(
        labelFlushOffset=-4, gridColor="#e7eef3", domain=False, labelColor="#465e72", titleColor="#41576a",
        labelFontSize=12, titlePadding=10, tickCount=4)
    st.altair_chart(chart, width="stretch", theme=None)


def bars(counts, title, color=TEAL, unit="ilan", decimals=0):
    df = counts.rename_axis("Kategori").reset_index(name="value")
    df["Değer"] = df.value.map(lambda v: f"{fmt(v,decimals)} {unit}")
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=5, size=18).encode(
        y=alt.Y("Kategori:N", sort="-x", title=None, axis=alt.Axis(labelLimit=115)),
        x=alt.X("value:Q", title=title, axis=alt.Axis(tickMinStep=0.01 if decimals else 1)),
        color=alt.value(color),
        tooltip=["Kategori:N", "Değer:N"])
    show(chart, max(120, 29 * len(df)))


@st.cache_data(show_spinner=False)
def training(source_stamp, split_stamp):
    x, _, y, _, _ = load_split()
    return x.assign(fiyat=y)


def distribution(frame):
    limit = int(np.ceil(frame.fiyat.max() / 10000) * 10000)
    left, right = st.columns(2)
    low = left.number_input("En düşük fiyat (TL)",0,limit,0,step=50000,key=f"low_{limit}")
    high = right.number_input("En yüksek fiyat (TL)",0,limit,min(limit,3000000),
                              step=50000,key=f"high_{limit}")
    st.caption(f"Seçili ilanlarda en yüksek fiyat {fmt(frame.fiyat.max())} TL.")
    if low >= high:
        st.info("En yüksek fiyat alt sınırdan büyük olmalı.")
        return
    prices = frame.fiyat[frame.fiyat.between(low, high)]
    if prices.empty:
        st.info("Bu aralıkta ilan yok. Fiyat aralığını genişlet.")
        return
    counts, edges = np.histogram(prices, bins=min(25,high-low), range=(low, high))
    df = pd.DataFrame(dict(start=edges[:-1], end=edges[1:], İlan=counts))
    df["Aralık"] = [f"{fmt(a)} – {fmt(b)} TL" for a,b in zip(edges,edges[1:])]
    show(alt.Chart(df).mark_rect(color=TEAL,stroke="white",strokeWidth=1).encode(
        x=alt.X("start:Q", title="İlan fiyatı (TL)", scale=alt.Scale(zero=False),
                axis=alt.Axis(format="~s")), x2=alt.X2("end:Q"),
        y=alt.Y("İlan:Q", axis=alt.Axis(tickMinStep=1)), y2=alt.datum(0), tooltip=["Aralık:N","İlan:Q"]))
    explain(f"Seçilen {fmt(len(frame))} ilanın {fmt(len(prices))} tanesi grafikte. "
            f"Bu aralıkta ortanca fiyat {fmt(prices.median())} TL. "
            "Her sütun bir fiyat aralığındaki ilan sayısını gösterir. Aralığı değiştirmek için yukarıdaki tutarları düzenle.")


def relationships(frame):
    key = st.radio("Fiyatla karşılaştır", ["Model yılı", "Kilometre"], horizontal=True)
    by_year = key == "Model yılı"
    groups = frame.yil.astype(int) if by_year else (frame.kilometre // 25000).astype(int)*25000
    df = frame.groupby(groups).fiyat.agg(["median","size"]).reset_index()
    df.columns = ["x","median","İlan"]
    df["Grup"] = df.x.map(lambda x: str(x) if by_year else f"{fmt(x)} – {fmt(min(x+24999,1000000))} km")
    df["Ortanca"] = df["median"].map(lambda p: f"{fmt(p)} TL")
    show(alt.Chart(df).mark_line(point=True, color=TEAL).encode(
        x=alt.X("x:Q", title=key if by_year else "25.000 km aralığının başlangıcı",
                axis=alt.Axis(format="d",tickMinStep=1),scale=alt.Scale(zero=False)),
        y=alt.Y("median:Q", title="Ortanca fiyat (TL)",axis=alt.Axis(format="~s")),
        tooltip=["Grup:N","Ortanca:N","İlan:Q"]).interactive(bind_y=False))
    explain("Her nokta bir grubun ortanca fiyatı. Noktaya dokunarak ilan sayısını gör. "
            "Az ilanlı gruplarda fiyatlar tek bir araçtan çok etkilenebilir. Marka ve donanım da gruplara göre değişir.")


def correlation(frame):
    data = frame.select_dtypes("number").rename(columns=FIELDS)
    corr = data.corr(method="spearman", min_periods=3)
    pairs = corr.rename_axis("A").reset_index().melt("A",var_name="B",value_name="r").dropna()
    related = corr["Fiyat"].drop("Fiyat").dropna()
    if related.empty:
        st.info("Bu seçimde fiyat ilişkisini hesaplayacak kadar farklı değer yok. Filtreleri genişlet.")
        return
    pairs["Katsayı"] = pairs.r.map(lambda v: fmt(v,2))
    base = alt.Chart(pairs).encode(
        x=alt.X("A:N",sort=list(data),title=None,axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("B:N",sort=list(data),title=None),
        tooltip=["A:N","B:N","Katsayı:N"])
    tiles = base.mark_rect().encode(color=alt.Color("r:Q", scale=alt.Scale(
        domain=[-1,0,1],range=[GOLD,"#f2f6f9",TEAL]),legend=None))
    labels = base.mark_text(fontSize=10).encode(text="Katsayı:N",
        color=alt.condition("abs(datum.r)>0.65",alt.value("white"),alt.value("#142f41")))
    show(tiles+labels, 300)
    feature = related.abs().idxmax()
    explain(f"Fiyatla en güçlü sıralama ilişkisi {feature.lower()} için görülüyor "
            f"(Spearman {fmt(related[feature],2)}). Yeşil aynı yönü, turuncu ters yönü gösterir. "
            "Boş hücrelerde katsayı hesaplanamadı. Bu ilişki tek başına neden veya modeldeki önem anlamına gelmez.")


@st.fragment
def explore():
    eda = load_json("eda_summary.json")
    st.subheader("Türkiye’de ikinci el ilanları")
    first, last = eda["year_range_raw"]
    start, end = eda["year_range_supported"]
    st.caption("Aşağıdaki grafikler ve kartlar Haziran 2025 ana veri setini gösterir.")
    with st.expander("2021–2025 modeller için ek fiyat verileri"):
        st.write("Emsal havuzunda 4.493 Haziran, 3.963 Ağustos ve 25.963 Aralık kaydı var. "
                 "Aynı marka, seri, donanım, yıl ve kilometreye sahip ilanlar birleştirildi. "
                 "Sonraki dönemlerin fiyatları Haziran 2025 düzeyine uyarlandı.")
        bars(pd.Series({"Haziran":4493,"Ağustos":3963,"Aralık":25963}),"Emsal kaydı")
        explain("34.419 emsal kaydının 4.493’ü Haziran eğitim verisinden geliyor. Bu sayılar ana veri setine doğrudan eklenmez.")
    summary([("Ham ilan",fmt(eda["raw_rows"]),f"{first}–{last} model yılları"),
             ("Temiz kayıt",fmt(eda["unique_rows"]),f"{start}–{end} model yılları"),
             ("Eğitim",fmt(eda["train_rows"]),"Grafiklerin kaynağı"),
             ("Test",fmt(eda["test_rows"]),"Değerlendirme için ayrıldı")])
    with st.container(border=True,key="panel_explore"):
        choice = st.selectbox("İncelenecek grafik", ["Fiyat dağılımı","Yakıt ve vites",
            "Yıl, kilometre ve fiyat","Korelasyonlar",MISSING],key="data_chart")
        if choice == MISSING:
            missing = pd.Series(eda["missing_by_column"]).rename(index=FIELDS)
            bars(missing[missing>0],"Eksik kayıt sayısı",BLUE)
            explain(f"Bu grafik {fmt(eda['raw_rows'])} ham ilanı kapsıyor. Boyalı ve değişen parça "
                    "bilgilerinin her biri 10.416 ilanda eksik. Bilgi eksikse parçayı hasarsız saymıyoruz.")
        else:
            try:
                path = ROOT/"data/raw"/load_json("source_copy.json")["filename"]
                train = training(path.stat().st_mtime_ns,(ROOT/"reports/split_manifest.json").stat().st_mtime_ns)
            except (OSError,ValueError,KeyError):
                st.info("Filtreli grafikler için doğrulanmış CSV ve veri bölümü gerekli. README’deki veri indirme adımını kontrol et.")
            else:
                a,b = st.columns(2)
                brand = a.selectbox("Marka filtresi",["Tüm markalar"]+sorted(train.marka.unique()),key="filter_brand")
                lo,hi = b.slider("Model yılı aralığı",start,end,(start,end),key="filter_year")
                frame = train[train.yil.between(lo,hi)]
                if brand != "Tüm markalar":
                    frame = frame[frame.marka==brand]
                st.caption(f"{fmt(len(frame))} eğitim ilanı · Ayrıntılar için grafiğin üzerine gel veya dokun.")
                if frame.empty:
                    st.info("Bu marka ve yıl aralığında eğitim ilanı yok. Yıl aralığını genişlet.")
                elif choice == "Fiyat dağılımı":
                    distribution(frame)
                elif choice == "Yakıt ve vites":
                    for col,color in [("yakit_tipi",TEAL),("vites_tipi",BLUE)]:
                        counts = frame[col].fillna("Bilinmiyor").value_counts()
                        st.markdown(f"**{FIELDS[col]} dağılımı**")
                        bars(counts,"İlan sayısı",color)
                        explain(f"En sık görülen kategori {counts.index[0]} ({fmt(counts.iloc[0])} ilan, "
                                f"%{fmt(100*counts.iloc[0]/len(frame),1)}). Bu oran yalnızca seçili ilanları kapsar.")
                elif choice == "Korelasyonlar":
                    correlation(frame)
                else:
                    relationships(frame)
    with st.expander("Model yılları, veri temizliği ve sütunlar"):
        st.write(f"Ham ilanlarda model yılları {first}–{last} aralığında. "
                 f"{fmt(eda['missing_by_column']['yil'])} ilanda model yılı belirtilmemiş. "
                 f"Model eğitiminde {start}–{end} aralığını kullandık.")
        st.write(
                 f"{eda['scope_excluded_rows']} kapsam dışı veya zorunlu alanı eksik ilan ve "
                 f"{eda['duplicates_removed_in_scope']} fazla tekrar çıkarıldı.")
        st.dataframe(pd.DataFrame([{"Model yılı":y,"Ham ilan":n}
                                   for y,n in eda["year_counts"].items()]),hide_index=True)
        dictionary = pd.read_csv(ROOT/"reports/data_dictionary.csv")
        st.dataframe(dictionary.rename(columns=dict(column="Sütun",description="Açıklama",unit="Birim",
            missing="Eksik",dtype="Tür",unique="Farklı değer")),hide_index=True)


def comparison(table):
    metric = st.radio("Karşılaştırma ölçütü", ["MAE","RMSE","R²"], horizontal=True)
    col = {"MAE":"cv_mae","RMSE":"cv_rmse","R²":"cv_r2"}[metric]
    table = table.copy()
    table["Aşama"] = table.stage.map({"baseline":"Başlangıç","tuned":"Optimize"})
    table["Model"] = table.model
    table["Skor"] = table[col].map(lambda x: fmt(x,3) if metric=="R²" else fmt(x)+" TL")
    title = "R²" if metric=="R²" else f"{metric} (TL)"
    show(alt.Chart(table).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("Model:N",title=None,sort=list(table.Model.unique()),axis=alt.Axis(labelLimit=120)),
        yOffset=alt.YOffset("Aşama:N",sort=["Başlangıç","Optimize"]),
        x=alt.X(col+":Q",title=title,scale=alt.Scale(zero=True),axis=alt.Axis(format="~s")),
        color=alt.Color("Aşama:N",scale=alt.Scale(domain=["Başlangıç","Optimize"],
            range=["#92a9c1",TEAL]),legend=alt.Legend(orient="top",title=None)),
        tooltip=["Model:N","Aşama:N","Skor:N"]),270)
    best = table.loc[table[col].idxmax() if metric=="R²" else table[col].idxmin()]
    direction = "yüksek" if metric=="R²" else "düşük"
    explain(f"{metric} için daha {direction} değer daha iyi. Bu ölçütte en iyi sonuç "
            f"{best.Model} · {best.Aşama} ({best.Skor}). Seçimi ortalama mutlak hataya göre yaptık. "
            "CatBoost marka, seri ve donanımı birlikte değerlendiriyor.")
    with st.expander("Tüm doğrulama puanlarını incele"):
        scores = table[["Model","Aşama"]].copy()
        for key,label in [("cv_mae","MAE (TL)"),("cv_rmse","RMSE (TL)"),("cv_r2","R²")]:
            scores[label] = table[key].map(lambda v:fmt(v,3 if key=="cv_r2" else 0))
        st.dataframe(scores,hide_index=True,width="stretch")


def predictions(test):
    view = st.radio("Grafik türü",["İlan ve tahmin","Tahmin hatası"],horizontal=True)
    residual = view == "Tahmin hatası"
    all_prices = st.toggle("Tüm fiyatları göster",key="all_prices")
    df = test if all_prices else test[(test.actual_price<=3000000)&(test.predicted_price<=3000000)]
    plot = pd.DataFrame({"İlan":df.actual_price, "Tahmin":df.predicted_price,
                         "Fark":df.actual_price-df.predicted_price,
                         "Araç":df.marka+" "+df.seri+" · "+df.yil.astype(int).astype(str)})
    x,y = ("Tahmin","Fark") if residual else ("İlan","Tahmin")
    axis = alt.Axis(format="~s")
    dots = alt.Chart(plot).mark_circle(size=18,opacity=.32,color=TEAL).encode(
        x=alt.X(x+":Q",title=x+" (TL)",axis=axis),
        y=alt.Y(y+":Q",title="İlan − tahmin (TL)" if residual else "Tahmin (TL)",axis=axis),
        tooltip=["Araç:N"]+[alt.Tooltip(k+":Q",title=k+" (TL)",format=".0f")
                             for k in ("İlan","Tahmin","Fark")])
    end = float(plot[["İlan","Tahmin"]].max().max())
    line = alt.Chart(pd.DataFrame({"a":[0,end],"b":[0,0 if residual else end]})).mark_line(
        color=GOLD,strokeDash=[6,4]).encode(x="a:Q",y="b:Q")
    show((dots+line).interactive(),330)
    note = ("Çizginin üstünde model düşük, altında yüksek fiyat biçmiş." if residual else
            "Çizginin üstünde tahmin ilandan yüksek, altında düşük.")
    scope = "Tüm test ilanları" if all_prices else "İlanı ve tahmini en fazla 3 milyon TL olan araçlar"
    explain(f"{scope} · {fmt(len(plot))} nokta. {note} Çizgiye yaklaştıkça hata azalır. "
            "Üstteki puanlar her zaman tüm test kümesine aittir.")
    with st.expander("Örnek araçlar ve tahminleri"):
        largest = st.checkbox("En büyük hataları göster")
        sample = df.nlargest(10,"absolute_error") if largest else df.sample(min(len(df),10),random_state=42)
        examples = pd.DataFrame({"Araç":plot.loc[sample.index,"Araç"],"İlan (TL)":sample.actual_price.map(fmt),
            "Tahmin (TL)":sample.predicted_price.map(fmt),"Mutlak hata (TL)":sample.absolute_error.map(fmt)})
        st.dataframe(examples,hide_index=True,width="stretch")


@st.fragment
def results():
    evaluation = load_json("v3/final_evaluation.json")
    m = evaluation["test_metrics"]
    st.subheader(f"{evaluation['model']} · Test karşılaştırması")
    st.caption(f"Modelin eğitimde görmediği {fmt(evaluation['test_rows'])} ilan · Haziran 2025")
    st.caption("Bu test ilanları önceki Random Forest sürümünde de değerlendirildi. Yeni ilanlardaki hata farklı olabilir.")
    summary([("MAE · Ortalama mutlak hata",fmt(m["mae"])+" TL","Tahminler ortalama ne kadar saptı?"),
             ("RMSE · Kök ortalama kare hata",fmt(m["rmse"])+" TL","Büyük sapmalara daha fazla ağırlık verir."),
             ("R² · Belirleme katsayısı",fmt(m["r2"],3),"Fiyat değişkenliğinin açıklanan payı.")])
    test = pd.read_csv(ROOT/"reports/v3/final_test_predictions.csv")
    st.write(f"İlanların yarısında mutlak hata **{fmt(test.absolute_error.median())} TL** veya altında. "
             f"En büyük sapma **{fmt(test.absolute_error.max())} TL** olduğu için büyük hatalar RMSE’yi yukarı çekiyor. "
             f"Model fiyat değişkenliğinin **%{fmt(100*m['r2'],1)}** kadarını açıklıyor. "
             "Bu oran tek bir tahminin doğru çıkma olasılığını vermez.")
    with st.container(border=True,key="panel_recent"):
        st.markdown("### 2021–2025 modellerde ne değişti?")
        before,after=evaluation["before"],evaluation["after"]
        summary([("Ortalama mutlak hata",fmt(after["mae"])+" TL","Önceki model "+fmt(before["mae"])+" TL"),
                 ("Ortalama yüzdesel hata","%"+fmt(after["mape"],2),"Önceki model %"+fmt(before["mape"],2)),
                 ("Ortanca mutlak hata",fmt(after["median"])+" TL","Önceki model "+fmt(before["median"])+" TL")])
        old=pd.read_csv(ROOT/"reports/v2/final_test_predictions.csv")
        df=test[test.yil>=2021].copy()
        df["Eski MAE (TL)"]=df.original_row_index.map(old.set_index("original_row_index").absolute_error)
        per_year=df.groupby("yil").agg({"original_row_index":"size","Eski MAE (TL)":"mean","absolute_error":"mean"})
        per_year.columns=["İlan","Eski MAE (TL)","Yeni MAE (TL)"]
        per_year.insert(0,"Yıl",per_year.index.astype(int).astype(str))
        for col in per_year.columns[2:]:
            per_year[col]=per_year[col].map(fmt)
        st.dataframe(per_year,hide_index=True,width="stretch")
        explain("Aynı 1.126 test ilanında önceki CatBoost ile yeni birleşik yöntem karşılaştırıldı. "
                "2025 için yalnızca 11 test ilanı var. 1980–2020 tahminleri değişmedi.")
    with st.container(border=True,key="panel_compare"):
        st.markdown("### Temel modellerin doğrulama sonuçları")
        st.caption("Bu grafik birleşim öncesi dört algoritmayı gösterir. Eğitim verisini üç gruba ayırıp her grubu sırayla doğrulamada kullandık. "
                   "Çubuklar bu üç turun ortalaması. Ayarları doğrulama hatasıyla seçtik.")
        comparison(pd.read_csv(ROOT/"reports/v2/tuning_comparison.csv"))
    with st.container(border=True,key="panel_examples"):
        st.markdown("### Tahminler ilanlara ne kadar yakın?")
        predictions(test)
    with st.container(border=True,key="panel_segment"):
        st.markdown("### Hata hangi araçlarda artıyor?")
        dimension = st.radio("Araç grubu",["Model yılı","Yakıt","Vites"],horizontal=True)
        groups = pd.read_csv(ROOT/"reports/v3/test_error_segments.csv")
        code = {"Model yılı":"year_segment","Yakıt":"yakit_tipi","Vites":"vites_tipi"}[dimension]
        groups = groups[groups.dimension==code].sort_values("mae",ascending=False).copy()
        groups["label"] = groups.category+" ("+groups["count"].map(fmt)+")"
        bars(groups.set_index("label").mae,"Ortalama mutlak hata (TL)",BLUE,"TL")
        high,low = groups.iloc[0],groups.iloc[-1]
        explain(f"En yüksek ortalama hata {high.category} grubunda ({fmt(high.mae)} TL), "
                f"en düşük {low.category} grubunda ({fmt(low.mae)} TL). "
                "Parantezler test ilanı sayısıdır. Küçük gruplarda birkaç araç sonucu çok değiştirebilir. "
                "TL cinsinden hata, grubun fiyat düzeyinden de etkilenir.")
        if groups["count"].sum() < len(test):
            st.caption(f"{len(test)-groups['count'].sum()} ilanda grup bilgisi eksik.")
