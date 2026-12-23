"""Range inputs, scenario summary and mileage chart for the shared vehicle form."""
from html import escape

import pandas as pd
import altair as alt
import streamlit as st

from src.analytics import show, TEAL
from src.inference import number_tr as fmt
from src.price_range import calculate,configs,filter_configs,with_support
from src.unified import DAMAGE

LABELS={"variant":"Donanım","source_year":"Teknik yıl","motor_hacmi":"Hacim (cm³)",
        "motor_gucu":"Güç (hp)","yakit_tipi":"Yakıt","vites_tipi":"Vites","kasa_tipi":"Gövde"}


def limits(label,unit,field,frame,maximum,reset):
    lo,hi=int(frame[field].min()),int(frame[field].max())
    # Explicit writes send the new values to the browser. Removing a key
    # alone leaves the previous vehicle's number in the mounted input.
    for key,value in (("lo_"+field,lo),("hi_"+field,hi)):
        if reset or key not in st.session_state:
            st.session_state[key]=value
    a,b=st.columns(2)
    minimum=a.number_input(f"En az {label} ({unit})",1,maximum,value=None,key="lo_"+field)
    maximum=b.number_input(f"En fazla {label} ({unit})",1,maximum,value=None,key="hi_"+field)
    return minimum,maximum


def show_support(result):
    counts=result.veri_destegi.value_counts()
    direct=result[result.method=="Aralık ilanları"]
    adapted=len(direct)<len(result)
    st.markdown("**Tahmin güvenilirliği**")
    if adapted:
        scope="Bu seçim" if direct.empty else "Bazı donanımlar"
        st.warning(f"**Veri desteği: Sınırlı**  \n{scope} için doğrudan Aralık 2025 ilanı bulunmuyor.")
    if not direct.empty:
        lo,hi=direct.yakin_ilan.min(),direct.yakin_ilan.max()
        extent=str(lo) if lo==hi else f"{lo}–{hi}"
        label=next(v for v in ["Sınırlı","Orta","Güçlü"] if v in counts)
        if adapted:
            st.caption(f"Aralık verisi bulunan donanımlarda tahmin başına {extent} yakın eğitim ilanı var.")
        else:
            note="En düşük destek" if direct.veri_destegi.nunique()>1 else "Veri desteği"
            display={"Sınırlı":st.warning,"Orta":st.info,"Güçlü":st.success}[label]
            display(f"{note} · {label} — Doğrudan Aralık tahmini başına {extent} yakın eğitim ilanı.")
    st.caption("Aynı marka, seri, yıl ve donanımda ±25.000 km içindeki Aralık ilanları sayılır. "
               "Bu gösterge doğruluk yüzdesi vermez.")
    with st.expander("Veri desteği nasıl belirleniyor?"):
        st.write("0–4 ilan sınırlı, 5–19 ilan orta, 20 ve üzeri güçlü destek sayılır. "
                 "Teknik, hasar veya kilometre düzeltmesi uygulanan tahminler en fazla orta düzeyde gösterilir. "
                 "Renk, şehir ve parça durumu ilan sayısını değiştirmez. Her satırın desteğini aşağıdaki tabloda görebilirsin.")


def plot(result):
    curve=result.groupby("kilometre").price.agg(["min","mean","max"]).reset_index()
    for k in ["min","mean","max"]:
        curve[k+"_tr"]=curve[k].map(lambda p:fmt(p)+" TL")
    st.markdown("**Kilometreye göre fiyat değişimi**")
    base=alt.Chart(curve).encode(x=alt.X("kilometre:Q",title="Kilometre",scale=alt.Scale(zero=False),
                                           axis=alt.Axis(format="d",tickMinStep=1)))
    y=alt.Y("mean:Q",title="Tahmin (TL)",scale=alt.Scale(zero=False),axis=alt.Axis(format="~s"))
    band=base.mark_area(color=TEAL,opacity=.16).encode(y=alt.Y("min:Q",title="Tahmin (TL)",scale=alt.Scale(zero=False)),y2="max:Q")
    line=base.mark_line(color=TEAL,strokeWidth=3).encode(y=y)
    points=base.mark_circle(color=TEAL,size=80).encode(y=y,tooltip=[
        alt.Tooltip("kilometre:Q",title="Km"),alt.Tooltip("min_tr:N",title="En düşük"),
        alt.Tooltip("mean_tr:N",title="Ortalama"),alt.Tooltip("max_tr:N",title="En yüksek")])
    show(band+line+points,260)
    change=curve["mean"].iloc[-1]-curve["mean"].iloc[0]
    verb="artıyor" if change>0 else "azalıyor"
    if abs(change)<.5:
        st.caption("İlk ve son kilometrede ortalama tahmin aynı.")
    else:
        st.caption(f"{fmt(curve.kilometre.iloc[0])} km’den {fmt(curve.kilometre.iloc[-1])} km’ye ortalama tahmin {fmt(abs(change))} TL {verb}.")
    st.caption("Çizgi her kilometre noktasındaki ortalamayı, gölgeli alan en düşük ve en yüksek tahminleri gösterir. Tek seçenekte çizgiler birleşir. Bu bir güven aralığı değildir.")


def reset_motor_bounds():
    st.session_state.pop("motor_context",None)


def from_slider():
    st.session_state.lo_km,st.session_state.hi_km=st.session_state.range_km


def from_inputs():
    st.session_state.range_km=tuple(sorted((st.session_state.lo_km,st.session_state.hi_km)))


def range_form(right,model,train,bundle,cars,colors,damage_label,variant):
    june,j,_,_,_,_=bundle
    first=cars.iloc[0]
    selection=(first.brand,first.model,int(first.year))
    if variant!="Tümü":
        cars=cars[cars.variant==variant]
    st.caption("Tek bir değer için alt ve üst sınıra aynı sayıyı gir. Örneğin 35.000 km için iki kutuya da 35000 yaz.")
    a,b=st.columns(2)
    bounds=(a.number_input("En az km",0,300000,20000,step=1000,key="lo_km",on_change=from_inputs),
            b.number_input("En fazla km",0,300000,50000,step=1000,key="hi_km",on_change=from_inputs))
    st.slider("Kilometre aralığı (km)",0,300000,tuple(sorted(bounds)),step=1,
              key="range_km",on_change=from_slider,label_visibility="collapsed")
    a,b=st.columns(2)
    color=a.selectbox("Renk",["Tümü",*colors],format_func=lambda c:colors.get(c,c),key="dec_color")
    city=b.selectbox("İlan şehri",["Tümü",*sorted(train.city.unique())],key="dec_city")
    if "Tümü" in (color,city):
        st.caption("Tümü seçilen renk ve şehirler Aralık ilanlarındaki sıklıklarına göre ağırlıklandırılır.")
    st.html('<div class="section"><b>02</b> Teknik özellikler</div>')
    frame=configs(cars,june,j)
    selected=None
    filters=[]
    capacity=power=None
    error=None
    use=st.toggle("Motor özelliklerine göre filtrele",value=not frame.empty,
                  disabled=frame.empty,key=f"range_use_{selection}_{variant}")
    if frame.empty:
        st.info("Bu seçim için birlikte kaydedilmiş motor verisi yok. Yalnızca kilometre aralığıyla tahmin yapabilirsin.")
    if use and not frame.empty:
        for col,field,label in zip(st.columns(3),["yakit_tipi","vites_tipi","kasa_tipi"],["Yakıt türü","Vites türü","Gövde tipi"]):
            choices=sorted(frame[field].dropna().unique())
            value=col.selectbox(label,["Tümü",*choices],key=f"range_{field}_{selection}_{variant}_{filters}")
            filters.append(value)
            if value!="Tümü":
                frame=frame[frame[field]==value]
        context=(*selection,variant,*filters)
        reset=st.session_state.get("motor_context")!=context
        st.session_state["motor_context"]=context
        if frame.motor_hacmi.notna().any():
            filter_volume=True
            if frame.motor_hacmi.isna().any():
                filter_volume=st.checkbox("Hacme göre filtrele (elektrikliler hariç)",key=f"range_volume_{context}")
            if filter_volume:
                capacity=limits("hacim","cm³","motor_hacmi",frame,10000,reset)
        else:
            st.caption("Elektrikli araçlarda motor hacmi kullanılmaz.")
        power=limits("güç","hp","motor_gucu",frame,2000,reset)
        try:
            selected=filter_configs(frame,capacity,power)
            if selected.empty:
                error="Bu sınırlar içinde kayıtlı motor yok. Aşağıdaki seçenekleri incele veya filtreyi genişlet."
            else:
                st.caption(f"{selected.variant.nunique()} donanımda {len(selected)} farklı teknik seçenek eşleşti.")
                if (selected.source_year!=first.year).any():
                    st.caption("Bazı teknik bilgiler aynı donanımın en fazla iki yıl yakınındaki ilanlarından alındı.")
        except ValueError as exc:
            error=str(exc)
        if error:
            st.button("Kayıtlı motor sınırlarına dön",key="reset_motor",on_click=reset_motor_bounds)
        with st.expander("Kayıtlı motor seçeneklerini incele"):
            st.dataframe(frame[list(LABELS)].rename(columns=LABELS),hide_index=True,width="stretch")
        st.caption("Yalnızca aynı ilanda birlikte görülen hacim ve güç değerleri kullanılır. Teknik kaydı eksik donanımlar filtre açıkken dışarıda kalır.")
    else:
        st.session_state.pop("motor_context",None)
        st.caption("Her donanımın önerilen teknik bilgileriyle yalnızca kilometre değişir.")
    with right,st.container(key="condition"):
        st.html('<div class="section"><b>03</b> Kondisyon ve fiyat</div>')
        a,b=st.columns(2)
        parts={field:col.selectbox(label,[None]+list(range(13)),format_func=damage_label,key="range_"+field)
               for col,field,label in [(a,DAMAGE[0],"Değişen parça"),(b,DAMAGE[1],"Boyalı parça")]}
        signature=("km-v3",model.param,*selection,variant,bounds,color,city,use,*filters,capacity,power,*parts.values())
        if st.session_state.get("range_input")!=signature:
            st.session_state.pop("range_result",None)
            st.session_state["range_input"]=signature
        single=bounds[0]==bounds[1] and all(not pair or pair[0]==pair[1] for pair in (capacity,power))
        if bounds[0]>bounds[1]:
            error="En az km, en fazla km değerinden büyük olamaz."
        if error:
            st.warning(error)
        if st.button("Fiyatı tahmin et →",type="primary",width="stretch",key="range_submit",disabled=bool(error)) and not error:
            try:
                with st.spinner("Motor seçenekleri ve kilometreler karşılaştırılıyor…"):
                    dist=train.groupby(["color","city"]).size().reset_index(name="count") if "Tümü" in (color,city) else None
                    predictions=calculate(model,bundle,cars,selected,bounds,color,city,
                        {**colors,"Silver Gray":"Gri (Gümüş)"},dist,parts)
                    st.session_state["range_result"]=with_support(predictions,train,selection)
            except ValueError as exc:
                st.error(str(exc))
        result=st.session_state.get("range_result")
        title=escape(f"{first.brand_label} {first.series_label} · {first.year}")
        km_text=fmt(bounds[0]) if bounds[0]==bounds[1] else f"{fmt(bounds[0])} – {fmt(bounds[1])}"
        if result is None:
            if error:
                return
            st.html(f"""<div class="summary"><div class="over">SEÇİLEN ARALIK</div>
                <strong>{title}</strong><div class="detail">{km_text} km · {escape(variant)}</div></div>""")
            st.caption("Eşleşen seçeneklerin ortalaması tek fiyat olarak gösterilir." if single else
                       "Farklı kilometreler seçtiğinde fiyat değişimini grafikte görebilirsin.")
            return
        prices=result.price
        n=result.kilometre.nunique()
        point=single or len(result)==1
        label="FİYAT TAHMİNİ" if point else "ORTALAMA TAHMİN"
        spread="" if point else f"""<div class="range-pair"><div>En düşük<b>{fmt(prices.min())} ₺</b></div>
             <div>En yüksek<b>{fmt(prices.max())} ₺</b></div></div>"""
        st.html(f"""<div class="summary"><div class="over">ARALIK 2025 · {label}</div>
             <div class="price">{fmt(prices.mean())} ₺</div><strong>{title}</strong>
             <div class="detail">{km_text} km · {escape(variant)}</div>{spread}</div>""")
        if n>1:
            st.caption(f"{len(result)//n} seçenek × {n} kilometre noktası. İki sınır dahil {len(result)} tahmin eşit ağırlıkla ortalandı.")
        elif len(result)>1:
            st.caption(f"{km_text} km için eşleşen {len(result)} seçeneğin eşit ağırlıklı ortalaması gösteriliyor.")
        else:
            st.caption(f"{result.donanim.iloc[0]} · {result.method.iloc[0]}")
        st.caption("Aralık 2025 ilan fiyatı tahminidir. Güncel piyasa ve satış tutarı farklı olabilir.")
        show_support(result)
        if n>1:
            plot(result)
        with st.expander("Tüm fiyat tahminlerini incele"):
            cols=["donanim","kilometre","price","veri_destegi","yakin_ilan","method","motor_hacmi","motor_gucu","yakit_tipi","vites_tipi","kasa_tipi"]
            st.dataframe(result[cols].assign(price=prices.map(fmt)).rename(columns={**LABELS,"donanim":"Donanım",
                "kilometre":"Km","price":"Tahmin (TL)","method":"Yöntem","veri_destegi":"Veri desteği",
                "yakin_ilan":"Yakın ilan"}),hide_index=True,width="stretch")
        st.download_button("Tüm tahminleri indir · CSV",result.to_csv(index=False).encode("utf-8-sig"),
                           "ototahmin_aralik_tahminleri.csv","text/csv",width="stretch")
        if len(result)==1 and result.method.iloc[0]=="Aralık ilanları":
            brand,family,year=selection
            variant=result.donanim.iloc[0]
            km=int(result.kilometre.iloc[0])
            group=train[(train.brand==brand)&(train.model==family)&(train.variant==variant)&(train.year==year)]
            near=group[(group.km-km).abs()<=25000]
            if len(near):
                st.markdown("**Aralık 2025 · Benzer ilanlar**")
                st.caption(f"{len(near)} yakın ilan · Ortanca {fmt(near.price.median())} TL")
                peers=near.loc[(near.km-km).abs().nsmallest(5).index]
                st.dataframe(pd.DataFrame({"Şehir":peers.city,"Km":peers.km.map(fmt),
                              "İlan (TL)":peers.price.map(fmt)}),hide_index=True,width="stretch")
        with st.expander("Fiyat nasıl hesaplanıyor?"):
            if result.method.ne("Aralık ilanları").any():
                st.write("Doğrudan Aralık ilanı bulunmayan donanımlarda CatBoost, Haziran 2025 verileriyle fiyat tahmini yapar. "
                         "Bu tahmini dönem ve şehir farklarını dikkate alarak Aralık 2025 düzeyine uyarlıyoruz. "
                         "Bu donanımların tahminlerini aynı döneme ait ilanlarla doğrudan karşılaştıramıyoruz.")
            st.write("Aynı araçta kilometre arttıkça fiyatın yükselmemesi için 0–300.000 km arasında 10.000 km arayla tahmin yapıyoruz. İzotonik regresyon, yükselen bölümleri dengeler. Bazı aralıklarda fiyat sabit kalabilir.")
            if result.method.eq("Aralık ilanları").any():
                st.write("Aralık ilanında görülen donanımlarda Ridge temel fiyatı hesaplar. Teknik bilgileri değiştirirsen eşleşen alanların etkisi Haziran modelinden alınır ve ±%20 ile sınırlandırılır.")
            st.write("Parça bilgileri model yılına göre ayrıca değerlendirilir.")
