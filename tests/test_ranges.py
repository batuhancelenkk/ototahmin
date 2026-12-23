import unittest
from streamlit.testing.v1 import AppTest
from src.inference import ROOT
from src.price_range import distances,filter_configs,with_support
from src.unified import mileage_curve,KM_GRID
import numpy as np
import pandas as pd


def app_range():
    app=AppTest.from_file(ROOT/"app.py",default_timeout=60).run()
    return app


class RangeTests(unittest.TestCase):
    def test_global_curve(self):
        raw=500000+100000*np.sin(KM_GRID/20000)
        km=np.arange(300001)
        prices=mileage_curve(raw,km,[10000,50000,50000])
        self.assertTrue((np.diff(prices)<=0).all())
        self.assertEqual(prices[35123],mileage_curve(raw,[35123],[10000,50000,50000])[0])
        declining=np.linspace(900000,100000,len(KM_GRID))
        np.testing.assert_allclose(mileage_curve(declining,KM_GRID),declining)

    def test_support(self):
        train=pd.DataFrame(dict(brand="a",model="b",year=2020,variant="c",
                                km=[0]*5+[50000]*15+[50001]))
        frame=pd.DataFrame(dict(donanim="c",kilometre=[25000,0,120000,25000,25000],
            method=["Aralık ilanları"]*4+["Aralık düzeyine uyarlama"],
            technical=1,damage=1,km_katsayisi=[1,1,1,.96,1]))
        out=with_support(frame,train,("a","b",2020))
        self.assertEqual(out.yakin_ilan.tolist(),[20,5,0,20,0])
        self.assertEqual(out.veri_destegi.tolist(),["Güçlü","Orta","Sınırlı","Orta","Dönem uyarlaması"])

    def test_filters(self):
        frame=pd.DataFrame({"motor_hacmi":[999,1200,None],"motor_gucu":[90,88,150]})
        self.assertTrue(filter_configs(frame,(999,999),(88,88)).empty)
        self.assertEqual(len(filter_configs(frame,None,(150,150))),1)
        self.assertEqual(distances((20000,50000)).tolist(),list(range(20000,50001,3000)))
        with self.assertRaises(ValueError):
            distances((1001,1000))
        with self.assertRaises(ValueError):
            filter_configs(frame,(1500,1000),(50,90))
        with self.assertRaisesRegex(ValueError,"her iki sınırı"):
            filter_configs(frame,None,(None,90))

    def test_restore_and_switch_engine_context(self):
        app=app_range()
        app.number_input(key="hi_motor_gucu").set_value(1).run()
        self.assertTrue(app.button(key="range_submit").disabled)
        app.button(key="reset_motor").click().run()
        self.assertEqual(app.number_input(key="hi_motor_gucu").value,100)
        self.assertFalse(app.button(key="range_submit").disabled)
        app.selectbox(key="dec_brand").select("tesla").run()
        app.selectbox(key="dec_series_tesla").select("modely").run()
        self.assertTrue(app.toggle[0].disabled)
        app.button(key="range_submit").click().run()
        self.assertTrue(app.session_state["range_result"].price.gt(0).all())
        app.selectbox(key="dec_year_tesla_modely").select(2024).run()
        self.assertNotIn("range_result",app.session_state)
        self.assertNotIn("lo_motor_hacmi",app.session_state)
        self.assertGreater(app.number_input(key="lo_motor_gucu").value,0)
        app.selectbox(key="dec_brand").select("bmw").run()
        app.selectbox(key="dec_series_bmw").select("3").run()
        app.selectbox(key="dec_year_bmw_3").select(2025).run()
        app.selectbox(key="dec_variant_bmw_3_2025").select("320i M Sport").run()
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        result=app.session_state["range_result"]
        self.assertEqual(set(result.donanim),{"320i M Sport"})
        self.assertEqual(set(result.yil),{2025})
        self.assertEqual(app.number_input(key="lo_motor_hacmi").value,result.motor_hacmi.min())
        self.assertTrue(result.price.gt(0).all())

    def test_endpoints_and_reset(self):
        app=app_range()
        self.assertFalse(app.exception)
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        result=app.session_state["range_result"]
        self.assertIn("veri_destegi",result)
        self.assertTrue(result.groupby("kilometre").price.mean().is_monotonic_decreasing)
        self.assertEqual(result.kilometre.nunique(),11)
        self.assertEqual(len(app.download_button),1)
        self.assertEqual(len(result),len(result.drop_duplicates(["donanim","kilometre","motor_gucu","motor_hacmi","yakit_tipi","vites_tipi","kasa_tipi"])))
        app.slider(key="range_km").set_range(10000,60000).run()
        self.assertNotIn("range_result",app.session_state)
        self.assertFalse(any(r.key=="estimate_mode" for r in app.radio))
        self.assertEqual(app.number_input(key="lo_km").value,10000)
        app.selectbox(key="dec_variant_renault_clio_2022").select("1.0 TCe Joy").run()
        for k,value in [("motor_hacmi",999),("motor_gucu",90)]:
            for side in ["lo_","hi_"]:
                app.number_input(key=side+k).set_value(value)
        for km in [20000,50000,35123]:
            app.number_input(key="lo_km").set_value(km)
            app.number_input(key="hi_km").set_value(km).run()
            self.assertEqual(tuple(app.slider(key="range_km").value),(km,km))
            app.button(key="range_submit").click().run()
            self.assertFalse(app.exception)
            point=app.session_state["range_result"]
            self.assertEqual(len(point),1)
            self.assertEqual(point.kilometre.iloc[0],km)
            if km!=35123:
                match=result[(result.kilometre==km)&(result.donanim=="1.0 TCe Joy")&
                             (result.motor_hacmi==999)&(result.motor_gucu==90)]
                self.assertAlmostEqual(match.price.iloc[0],point.price.iloc[0],places=4)
        app.number_input(key="hi_km").set_value(1000).run()
        self.assertTrue(app.button(key="range_submit").disabled)

    def test_empty_and_specific(self):
        app=app_range()
        app.number_input(key="lo_motor_hacmi").set_value(999)
        app.number_input(key="hi_motor_hacmi").set_value(999)
        app.number_input(key="lo_motor_gucu").set_value(88)
        app.number_input(key="hi_motor_gucu").set_value(88).run()
        self.assertTrue(app.button(key="range_submit").disabled)
        app.number_input(key="hi_motor_gucu").set_value(90).run()
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        result=app.session_state["range_result"]
        self.assertEqual(set(result.motor_gucu),{90})
        self.assertEqual(set(result.motor_hacmi),{999})

    def test_vehicle_switch_resets_bounds_before_first_quote(self):
        app=app_range()
        app.number_input(key="hi_motor_gucu").set_value(90).run()
        app.number_input(key="lo_km").set_value(25000).run()
        self.assertEqual(app.number_input(key="hi_motor_gucu").value,90)
        for brand in ("bmw","renault"):
            app.selectbox(key="dec_brand").select(brand).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.number_input(key="lo_km").value,25000)
            self.assertNotIn("range_result",app.session_state)
            self.assertFalse(app.button(key="range_submit").disabled)
            app.button(key="range_submit").click().run()
            self.assertFalse(app.exception)
            result=app.session_state["range_result"]
            self.assertTrue(result.price.gt(0).all())
            self.assertEqual(set(result.marka.str.lower()),{brand})
            for field in ("motor_hacmi","motor_gucu"):
                self.assertEqual(app.number_input(key="lo_"+field).value,result[field].min())
                self.assertEqual(app.number_input(key="hi_"+field).value,result[field].max())

    def test_mileage_only(self):
        app=app_range()
        app.toggle[0].set_value(False).run()
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        result=app.session_state["range_result"]
        self.assertEqual(len(result),11*result.donanim.nunique())

    def test_electric(self):
        app=app_range()
        app.selectbox(key="dec_brand").select("tesla").run()
        app.selectbox(key="dec_series_tesla").select("modely").run()
        app.selectbox(key="dec_year_tesla_modely").select(2024).run()
        self.assertNotIn("lo_motor_hacmi",app.session_state)
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        result=app.session_state["range_result"]
        self.assertTrue(result.motor_hacmi.isna().all())
        self.assertTrue(result.motor_gucu.gt(0).all())

    def test_fallback_brand(self):
        app=app_range()
        app.selectbox(key="dec_brand").select("ferrari").run()
        app.selectbox(key="dec_color").select("White").run()
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        self.assertTrue((app.session_state["range_result"].price>0).all())
        self.assertEqual(set(app.session_state["range_result"].veri_destegi),{"Dönem uyarlaması"})
        self.assertIn("Bu seçim için doğrudan Aralık 2025 ilanı bulunmuyor",app.warning[0].value)
        self.assertNotIn("Haziran",app.warning[0].value)
        details=next(e for e in app.expander if e.label=="Fiyat nasıl hesaplanıyor?")
        self.assertTrue(any("Haziran 2025" in s.value for s in details.markdown))

    def test_mixed_support_message(self):
        app=AppTest.from_string("""
import pandas as pd
from src.range_ui import show_support
show_support(pd.DataFrame({
    "method":["Aralık ilanları","Aralık düzeyine uyarlama"],
    "veri_destegi":["Güçlü","Dönem uyarlaması"],
    "yakin_ilan":[25,0]
}))
""").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.warning),1)
        self.assertIn("Bazı donanımlar",app.warning[0].value)
        self.assertIn("25 yakın eğitim ilanı",app.caption[0].value)
