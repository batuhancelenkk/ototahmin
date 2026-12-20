"""Rebuild from frozen Turkey settings without new search or test scoring."""
from importlib.metadata import version
from pathlib import Path
import json
import sys
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_split
from src.preprocessing import make_model_pipeline


def rebuild_v1():
    target=ROOT/'models/final_model.joblib'
    if target.exists():raise RuntimeError('Model already exists; not overwritten.')
    selection=json.loads((ROOT/'reports/model_selection.json').read_text(encoding='utf-8'))
    source=json.loads((ROOT/'data/source.json').read_text(encoding='utf-8'))
    if source['sha256']!=selection['source_sha256']:raise RuntimeError('Selection belongs to a different dataset.')
    for package,expected in selection['versions'].items():
        if version(package)!=expected:raise RuntimeError('Use requirements-lock.txt to reproduce versions.')
    winner=selection['winner'];classes={'Ridge':Ridge,'Random Forest':RandomForestRegressor,'Gradient Boosting':GradientBoostingRegressor}
    X,_,y,_,_=load_split()
    pipeline=make_model_pipeline(classes[winner['model']](**winner['params']),winner['scale_numeric']).fit(X,y)
    target.parent.mkdir(exist_ok=True);joblib.dump(pipeline,target)
    print('Rebuilt selected model from fixed training data and settings; no test scoring.')


if __name__ == "__main__":
    if "--v1" in sys.argv:
        rebuild_v1()
    else:
        if not (ROOT/"models/december.joblib").exists():
            from train_december import main as restore_december
            sys.argv.append("--rebuild")
            restore_december()
        from upgrade_model import main as rebuild_cat
        if not (ROOT/"models/vehicle_v2.joblib").exists():
            sys.argv.append("--rebuild")
            rebuild_cat()
        if "--historical" in sys.argv:
            from merge_market import main as merge
            if not (ROOT/"models/final_model.joblib").exists():
                rebuild_v1()
            if not (ROOT/"models/market_v3.joblib").exists():
                merge(rebuild=True)
