"""Verify current train-fitted preprocessing without training a price model."""
from pathlib import Path
import sys,json,joblib,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_split
from src.preprocessing import make_preprocessor,NUMERIC_COLUMNS

def main():
    X,T,_,_,_=load_split();p=make_preprocessor();A=p.fit_transform(X)
    imputer=p.named_steps['columns'].named_transformers_['numeric'].named_steps['imputer'];before=imputer.statistics_.copy()
    B=p.transform(T);np.testing.assert_array_equal(before,imputer.statistics_)
    assert np.isfinite(A).all() and np.isfinite(B).all() and A.shape[1]==B.shape[1]
    joblib.dump(p,ROOT/'models/preprocessor.joblib')
    report={'train_rows':len(X),'test_rows':len(T),'output_features':A.shape[1],'training_numeric_medians':dict(zip(NUMERIC_COLUMNS,before.tolist())),'test_did_not_change_training_statistics':True,'unit_note':'km, cm³, hp; prices TRY; no old CarDekho units'}
    (ROOT/'reports/preprocessing_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(report)

if __name__=='__main__':main()
