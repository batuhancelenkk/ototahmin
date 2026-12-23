import unittest
import joblib
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
from src.inference import ROOT,load_json
from src.december import data,split,FIELDS,GROUP,TARGET,R


class DecemberTests(unittest.TestCase):
    def test_split_and_model(self):
        d,_=data()
        train,test=split(d,42,.2)
        fit,valid=split(train,73,.2)
        for a,b in ((train,test),(fit,valid)):
            self.assertTrue(a[GROUP].merge(b[GROUP],on=GROUP).empty)
        p=joblib.load(TARGET).predict(test[FIELDS])
        saved=pd.read_csv(R/"cv_predictions.csv")
        np.testing.assert_array_equal(saved.row,test.index)
        np.testing.assert_allclose(saved.prediction,p)
        report=load_json("december/cv_evaluation.json")
        for mask,key in [(test.year>0,"overall"),(test.year>=2021,"recent")]:
            for stage,values in [("before",p),("after",saved.corrected.to_numpy())]:
                errors=abs(test.price[mask]-values[mask])
                self.assertAlmostEqual(errors.mean(),report[key][stage]["mae"])
                self.assertAlmostEqual((errors/test.price[mask]).mean()*100,report[key][stage]["mape"])
        from src.unified import KM_GRID, mileage_curve
        model=joblib.load(TARGET)
        for year in [2021,2024,2025]:
            i=np.flatnonzero(test.year.to_numpy()==year)[0]
            car=test.iloc[i]
            rows=pd.concat([test.iloc[[i]]]*len(KM_GRID),ignore_index=True).assign(km=KM_GRID)
            keys=["brand","model","year","variant"]
            observed=train.loc[(train[keys]==car[keys]).all(axis=1),"km"]
            expected=mileage_curve(model.predict(rows),car.km,observed)
            self.assertAlmostEqual(expected,saved.corrected.iloc[i],places=4)

    def test_grouped_selection(self):
        rows=pd.read_csv(R/"cv_folds.csv")
        self.assertEqual(len(rows),45)
        self.assertEqual(len(rows.drop_duplicates(["model","param","fold"])),45)
        self.assertTrue((rows.fit+rows.valid==202306).all())
        self.assertTrue((rows.groupby(["model","param"]).valid.sum()==202306).all())
        means=rows.groupby(["model","param"]).mae.mean()
        winner=joblib.load(TARGET)
        self.assertEqual((winner.name,winner.param),means.idxmin())
        self.assertAlmostEqual(means.min(),load_json("december/cv_selection.json")["winner"]["mae"])

    def test_bmw_direct_and_adjusted(self):
        app=AppTest.from_file(ROOT/"app.py",default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(any(t.key=="archive" for t in app.toggle))
        app.selectbox(key="dec_brand").select("bmw").run()
        app.selectbox(key="dec_series_bmw").select("3").run()
        app.selectbox(key="dec_year_bmw_3").select(2025).run()
        app.selectbox(key="dec_variant_bmw_3_2025").select("320i Sport Line").run()
        app.number_input(key="lo_km").set_value(50000).run()
        app.number_input(key="hi_motor_hacmi").set_value(1500)
        app.number_input(key="hi_motor_gucu").set_value(163)
        app.selectbox(key="dec_color").select("White")
        app.selectbox(key="dec_city").select("İstanbul").run()
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.download_button),1)
        row=pd.DataFrame([["bmw","3","320i Sport Line",2025,50000,"White","İstanbul"]],columns=FIELDS)
        # Check raw model and constrained user-facing price independently.
        result=app.session_state["range_result"].iloc[0]
        self.assertAlmostEqual(joblib.load(TARGET).predict(row)[0],result.base)
        self.assertAlmostEqual(result.price,result.base*result.km_katsayisi)
        app.number_input(key="lo_km").set_value(20000).run()
        app.button(key="range_submit").click().run()
        curve=app.session_state["range_result"]
        self.assertTrue(curve.price.is_monotonic_decreasing)
        if curve.base.iloc[-1]>curve.base.iloc[0]:
            self.assertNotAlmostEqual(result.km_katsayisi,1)
        self.assertAlmostEqual(result.price,curve.price.iloc[-1])
        self.assertEqual(app.session_state["range_result"].vites_tipi.iloc[0],"Otomatik")
        app.number_input(key="lo_motor_gucu").set_value(100).run()
        self.assertEqual(len(app.download_button),0)
        app.selectbox(key="dec_variant_bmw_3_2025").select("320i M Sport").run()
        self.assertEqual(app.number_input(key="lo_motor_gucu").value,170)
        self.assertEqual(app.number_input(key="lo_motor_hacmi").value,1597)
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        self.assertGreater(app.session_state["range_result"].period_ratio.iloc[0],1)
        app.number_input(key="lo_km").set_value(30000).run()
        self.assertNotIn("range_result",app.session_state)

    def test_analytics(self):
        app=AppTest.from_file(ROOT/"app.py",default_timeout=60).run()
        for option in app.selectbox(key="km_audit").options:
            app.selectbox(key="km_audit").select(option).run()
            self.assertFalse(app.exception)
        app.selectbox(key="dec_filter").select("toyota").run()
        for option in ["Şehirler","Renkler","Korelasyonlar","Yıl, kilometre ve fiyat"]:
            app.selectbox(key="dec_graph").select(option).run()
            self.assertFalse(app.exception)
        app.toggle(key="dec_examples").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertIn("90.220 TL",str([h.proto.body for h in app.get("html")]))
        app.slider(key="result_years").set_range(2021,2025).run()
        self.assertIn("129.019 TL",str([h.proto.body for h in app.get("html")]))
        app.radio(key="result_stage").set_value("Düzeltme öncesi").run()
        self.assertFalse(app.exception)
        html=str([h.proto.body for h in app.get("html")])
        self.assertIn("90.226 TL",html)
        self.assertIn("129.052 TL",html)
        app.toggle(key="dec_examples").set_value(False).run()
        app.radio(key="explore_scope").set_value("Araç kataloğu").run()
        self.assertFalse(app.exception)
        html=str([h.proto.body for h in app.get("html")])
        for total in ("15.506","10.959","4.547"):
            self.assertIn(total,html)
        self.assertEqual(len(app.selectbox(key="catalog_brand").options),77)
        app.selectbox(key="catalog_brand").select("Ferrari").run()
        app.slider(key="catalog_year").set_range(1980,1980).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("kayıt yok" in msg.value for msg in app.info))
        app.radio(key="explore_scope").set_value("İlan fiyatları").run()
        self.assertFalse(app.exception)

    def test_all_colors_and_cities(self):
        app=AppTest.from_file(ROOT/"app.py",default_timeout=60).run()
        self.assertEqual(app.selectbox(key="dec_color").value,"Tümü")
        self.assertEqual(app.selectbox(key="dec_city").value,"Tümü")
        app.selectbox(key="dec_variant_renault_clio_2022").select("1.0 TCe Joy").run()
        app.toggle[0].set_value(False).run()
        app.number_input(key="lo_km").set_value(50000).run()
        train,_=split(data()[0],42,.2)
        model=joblib.load(TARGET)
        pairs=train.groupby(["color","city"]).size().reset_index(name="count")
        for color,city in [("Tümü","İstanbul"),("White","Tümü"),("Tümü","Tümü")]:
            app.selectbox(key="dec_color").select(color)
            app.selectbox(key="dec_city").select(city).run()
            self.assertNotIn("range_result",app.session_state)
            app.button(key="range_submit").click().run()
            self.assertFalse(app.exception)
            b,m,y,v,km="renault","clio",2022,"1.0 TCe Joy",50000
            rows=pairs.assign(brand=b,model=m,year=y,variant=v,km=km)
            if color!="Tümü":
                rows["color"]=color
            if city!="Tümü":
                rows["city"]=city
            expected=np.average(model.predict(rows[FIELDS]),weights=rows["count"])
            self.assertAlmostEqual(app.session_state["range_result"].price.mean(),expected)
        app.selectbox(key="dec_brand").select("ferrari").run()
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        self.assertGreater(app.session_state["range_result"].price.mean(),0)
