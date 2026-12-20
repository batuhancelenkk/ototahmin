"""Regression tests for multi-period comparables."""
import unittest
import joblib
import pandas as pd
import numpy as np
from src.market import ROOT, IDENTITY, COLUMNS, extras, project, fit_pool, Comparables
from src.data import load_split
from src.inference import load_json


@unittest.skipUnless((ROOT/"models/market_v3.joblib").exists(),"Optional historical experiment")
class MarketChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.t,cls.y,cls.z,_=load_split()
        cls.model=joblib.load(ROOT/"models/market_v3.joblib")

    def test_extra_separation(self):
        additional=extras(self.x,self.t)
        self.assertFalse(additional.duplicated(IDENTITY).any())
        self.assertTrue(additional.merge(project(pd.concat([self.x,self.t])),on=IDENTITY).empty)
        pool,_=fit_pool(self.x,self.y,additional)
        self.assertEqual(len(pool),34419)
        self.assertFalse(pool.duplicated(IDENTITY).any())
        self.assertTrue(pool.year.between(2021,2025).all())

    def test_same_holdout(self):
        # Recompute locally so row-level vehicle data need not be published.
        old=joblib.load(ROOT/"models/vehicle_v2.joblib").predict(self.t)
        p=self.model.predict(self.t)
        mask=self.t.yil.to_numpy()>=2021
        np.testing.assert_allclose(p[~mask],old[~mask])
        self.assertEqual(mask.sum(),1126)
        error=np.abs(self.z.to_numpy()[mask]-p[mask])
        self.assertLess(error.mean(),np.abs(self.z.to_numpy()[mask]-old[mask]).mean())
        result=load_json("v3/final_evaluation.json")["after"]
        self.assertAlmostEqual(result["mae"],error.mean())
        self.assertAlmostEqual(result["mape"],100*np.mean(error/self.z.to_numpy()[mask]))

    def test_june_only_reference(self):
        pool,_=fit_pool(self.x,self.y,pd.DataFrame(columns=COLUMNS))
        self.model.reference=Comparables(pool)
        try:
            mask=self.t.yil>=2021
            error=abs(self.z[mask]-self.model.predict(self.t[mask]))
            self.assertAlmostEqual(error.mean(),211225.3029168225,places=2)
        finally:
            self.model.reference=joblib.load(ROOT/"models/market_v3.joblib").reference
