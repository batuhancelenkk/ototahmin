import unittest
import numpy as np
import pandas as pd
from src.preprocessing import make_preprocessor, CarFeatures


def sample():
    return pd.DataFrame({'marka':['Renault','Toyota','BMW'],'seri':['Clio','Corolla','3 Serisi'],'model':['Joy','1.6','320i'],
                         'yil':[2021,2022,2025],'kilometre':[0,50000,100000],'vites_tipi':['Düz','Otomatik','Yarı Otomatik'],
                         'yakit_tipi':['Benzin','Hibrit','Dizel'],'kasa_tipi':['Sedan']*3,'renk':['Beyaz']*3,'kimden':['Sahibinden']*3,
                         'motor_hacmi':[1000,2000,np.nan],'motor_gucu':[90,150,np.nan],'degisen_sayisi':[0,1,np.nan],'boyali_sayisi':[0,2,np.nan]})


class PreprocessingChecks(unittest.TestCase):
    def test_missing_vs_no_damage(self):
        parsed=CarFeatures().fit_transform(sample())
        self.assertEqual(parsed.loc[0,'degisen_sayisi'],0)
        self.assertTrue(np.isnan(parsed.loc[2,'degisen_sayisi']))

    def test_train_only_statistics_and_unknown_categories(self):
        pipeline=make_preprocessor().fit(sample())
        imputer=pipeline.named_steps['columns'].named_transformers_['numeric'].named_steps['imputer']
        before=imputer.statistics_.copy();self.assertEqual(before[2],1500)
        new=sample().iloc[[0]].copy();new['marka']='Yeni marka';new['motor_hacmi']=9000
        self.assertTrue(np.isfinite(pipeline.transform(new)).all())
        np.testing.assert_array_equal(before,imputer.statistics_)

    def test_no_id_or_target_leakage(self):
        data=sample();pipe=make_preprocessor().fit(data);expected=pipe.transform(data)
        data['id']=[1,2,3];data['fiyat']=[1,999999,88]
        np.testing.assert_array_equal(expected,pipe.transform(data))
        self.assertFalse(any('fiyat' in n for n in pipe.get_feature_names_out()))

    def test_all_missing_and_invalid_numeric(self):
        data=sample();data['motor_hacmi']=np.nan;data['motor_gucu']=[-1,0,np.inf]
        self.assertTrue(np.isfinite(make_preprocessor().fit_transform(data)).all())
