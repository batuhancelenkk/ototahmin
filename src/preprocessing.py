"""Turkey listings: schema and fold-fitted imputation / category encoding."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NUMERIC_COLUMNS = ["yil", "kilometre", "motor_hacmi", "motor_gucu", "degisen_sayisi", "boyali_sayisi"]
CATEGORY_COLUMNS = ["marka", "seri", "model", "vites_tipi", "yakit_tipi", "kasa_tipi", "renk", "kimden"]
RAW_COLUMNS = NUMERIC_COLUMNS + CATEGORY_COLUMNS


def clean_text(series):
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.replace("İ", "i").str.replace("I", "ı").str.lower().replace({"": pd.NA})


class CarFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        if set(RAW_COLUMNS) - set(X.columns):
            raise ValueError("Required raw columns are missing.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        if set(RAW_COLUMNS) - set(X.columns):
            raise ValueError("Required vehicle fields are missing.")
        result = pd.DataFrame(index=X.index)
        for column in NUMERIC_COLUMNS:
            value = pd.to_numeric(X[column], errors="coerce").astype(float)
            valid = np.isfinite(value) & (value >= 0)
            if column in ["yil", "motor_hacmi", "motor_gucu"]:
                valid &= value > 0
            if column in ["yil", "degisen_sayisi", "boyali_sayisi"]:
                valid &= value.mod(1).eq(0)
            result[column] = value.where(valid)
        for column in CATEGORY_COLUMNS:
            value = clean_text(X[column])
            result[column] = value.astype(object).where(value.notna(), np.nan)
        return result[RAW_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(RAW_COLUMNS, dtype=object)


def make_preprocessor(scale_numeric=True):
    numeric = [("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale_numeric:
        numeric.append(("scaler", StandardScaler()))
    columns = ColumnTransformer([
        ("numeric", Pipeline(numeric), NUMERIC_COLUMNS),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, max_categories=64, sparse_output=False)),
        ]), CATEGORY_COLUMNS),
    ])
    return Pipeline([("features", CarFeatures()), ("columns", columns)])


def make_model_pipeline(estimator, scale_numeric=True):
    # Fixed a priori; inverse transform returns original TRY prices for scoring.
    model = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("preprocessing", make_preprocessor(scale_numeric)), ("model", model)])
