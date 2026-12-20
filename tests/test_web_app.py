import json
import unittest
import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.inference import ROOT,make_input,predict_price,load_json


def vehicle(**changes):
    options=load_json('form_options.json')
    brand='Renault';series='Clio';variants=options['models'][f'{brand}|{series}']
    values=dict(brand=brand,series=series,variant=variants[0] if variants else None,year=2025,km=10000,
                fuel='Benzin',transmission='Düz',body='Hatchback/5',color='Beyaz',seller='Sahibinden',
                engine=1500,power=100,replaced=None,painted=None)
    values.update(changes);return make_input(**values)


class AppChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=joblib.load(ROOT/'models/vehicle_v2.joblib')

    def test_2021_to_2025_predictions(self):
        for year in range(2021,2026):
            with self.subTest(year=year):self.assertTrue(np.isfinite(predict_price(self.model,vehicle(year=year))))

    def test_invalid_values_and_unknown_damage(self):
        for changes in [dict(year=2026),dict(km=-1),dict(km=1000001),dict(power=np.inf),dict(replaced=-1),dict(painted=1.5)]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):vehicle(**changes)
        row=vehicle(replaced=0,painted=None)
        self.assertEqual(row.iloc[0].degisen_sayisi,0);self.assertTrue(pd.isna(row.iloc[0].boyali_sayisi))

    def test_unified_coverage_and_damage(self):
        app=AppTest.from_file(ROOT/"app.py",default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs),4)
        self.assertEqual(len(app.selectbox(key="dec_brand").options),76)
        app.selectbox(key="dec_brand").select("ferrari").run()
        self.assertFalse(app.exception)
        app.button(key="range_submit").click().run()
        result=app.session_state["range_result"]
        self.assertEqual(result.method.iloc[0],"Aralık düzeyine uyarlama")
        app.selectbox(key="range_degisen_sayisi").select(0).run()
        self.assertEqual(len(app.download_button),0)
        app.button(key="range_submit").click().run()
        clean=app.session_state["range_result"].price.mean()
        app.selectbox(key="range_degisen_sayisi").select(2).run()
        app.button(key="range_submit").click().run()
        self.assertLess(app.session_state["range_result"].price.mean(),clean)
        app.selectbox(key="range_boyali_sayisi").select(12).run()
        app.button(key="range_submit").click().run()
        self.assertTrue(app.error)
        self.assertEqual(len(app.download_button),0)

    def test_technical_defaults_and_missing_values(self):
        app=AppTest.from_file(ROOT/"app.py",default_timeout=60).run()
        app.selectbox(key="dec_brand").select("acura").run()
        self.assertFalse(app.exception)
        app.button(key="range_submit").click().run()
        self.assertFalse(app.exception)
        self.assertGreater(app.session_state["range_result"].price.mean(),0)
        app.selectbox(key="dec_brand").select("renault").run()
        self.assertNotIn("range_result",app.session_state)
        self.assertFalse(app.exception)

    def test_catalog_all_families(self):
        from src.catalog import available, configuration, matching, variants
        from src.data import load_split
        x,_,_,_,_=load_split()
        groups=x.groupby(["marka","seri"])
        self.assertEqual(groups.ngroups,532)
        for name,family in groups:
            rows=available(family,family.yil.max())
            variant=next(iter(variants(rows)),None)
            fields=configuration(rows,variant)
            query=pd.DataFrame([dict(model=variant,**fields)])
            self.assertFalse(matching(rows,query).empty,name)
