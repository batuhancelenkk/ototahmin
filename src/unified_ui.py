"""Single form for December prices and technical scenarios."""
import streamlit as st
import joblib
from src.range_ui import range_form
from src.data import load_split
from src.inference import ROOT
from src.unified import catalog, options, price_factors, damage_effect

CAT=ROOT/"models/vehicle_v2.joblib"


@st.cache_resource(show_spinner="Araç kataloğu eşleştiriliyor…")
def prepare(_train,dec_stamp,june_stamp,cat_stamp,split_stamp):
    june,_,price,_,_=load_split()
    d,j=catalog(_train,june,price)
    menu=options(d,j)
    return (june,j,menu,price_factors(d,j),damage_effect(june,price,j),
            joblib.load(CAT))


def damage_label(value):
    return "Bilinmiyor" if value is None else ("Yok (0)" if value==0 else str(value))


@st.fragment
def estimate(model,train,bundle,colors):
    menu=bundle[2]
    left,right=st.columns([1.15,1],gap="medium")
    with left,st.container(key="specs"):
        st.html('<div class="section"><b>01</b> Araç bilgileri</div>')
        a,b=st.columns(2)
        names=menu.set_index("brand").brand_label.to_dict()
        brands=sorted(names,key=lambda k:names[k].casefold())
        brand=a.selectbox("Marka",brands,index=brands.index("renault"),
                          format_func=names.get,key="dec_brand")
        cars=menu[menu.brand==brand]
        labels=cars.set_index("model").series_label.to_dict()
        series=sorted(labels,key=lambda k:labels[k])
        family=b.selectbox("Seri",series,index=series.index("clio") if "clio" in series else 0,
                           format_func=labels.get,key=f"dec_series_{brand}")
        cars=cars[cars.model==family]
        a,b=st.columns(2)
        years=sorted(map(int,cars.year.unique()),reverse=True)
        year=a.selectbox("Model yılı",years,index=years.index(2022) if 2022 in years else 0,
                         key=f"dec_year_{brand}_{family}")
        cars=cars[cars.year==year]
        variant=b.selectbox("Model / donanım",["Tümü",*cars.variant.tolist()],
                            key=f"dec_variant_{brand}_{family}_{year}")
        range_form(right,model,train,bundle,cars,colors,damage_label,variant)
