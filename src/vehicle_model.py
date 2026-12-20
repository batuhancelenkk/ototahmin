"""Vehicle-specific categories without the previous 64-level limit."""
import numpy as np
from catboost import CatBoostRegressor
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, RegressorMixin
from src.preprocessing import CarFeatures, CATEGORY_COLUMNS


class VehicleFeatures(CarFeatures):
    def transform(self, X):
        data = super().transform(X)
        for col in CATEGORY_COLUMNS:
            data[col] = data[col].fillna("(eksik)").astype(str)
        data["family"] = data.marka + "|" + data.seri
        data["trim"] = data.family + "|" + data.model
        data["km_per_year"] = data.kilometre / (2026 - data.yil)
        return data


class LogPrice(RegressorMixin, BaseEstimator):
    def __init__(self, params):
        self.params = params

    def fit(self, X, y):
        self.regressor_ = CatBoostRegressor(
            **self.params, cat_features=CATEGORY_COLUMNS+["family","trim"],
            random_seed=42, thread_count=6, allow_writing_files=False,
            verbose=False, max_ctr_complexity=1)
        self.regressor_.fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.expm1(self.regressor_.predict(X))


def build(params):
    return Pipeline([("features", VehicleFeatures()), ("model", LogPrice(params))])
