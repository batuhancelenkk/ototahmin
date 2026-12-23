"""Exercise every catalog trim using the same price path as the form."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
from src.data import load_split
from src.december import TARGET, data, split
from src.price_range import calculate, configs, filter_configs
from src.unified import DAMAGE, catalog, damage_effect, options, price_factors


def init(factors, damage):
    global model, shared
    model = joblib.load(TARGET)
    shared = (factors, damage, joblib.load("models/vehicle_v2.joblib"))


def check(cars, june, j):
    # technical_rows only considers entries in this brand and series.
    bundle = (june, j, cars, *shared)
    frame = configs(cars, june, j)
    if not frame.empty:
        assert frame.motor_gucu.between(1, 2000).all()
        assert frame.motor_hacmi.dropna().between(1, 10000).all()
        def limits(s):
            return (int(s.min()), int(s.max()))
        cap = limits(frame.motor_hacmi) if frame.motor_hacmi.notna().all() else None
        assert len(filter_configs(frame, cap, limits(frame.motor_gucu))) == len(frame)
        for spec in frame.itertuples():
            car = cars.loc[spec.item]
            assert abs(car.year-spec.source_year) <= 2 and car.variant == spec.variant
            assert ((j.trim == car.trim) & (j.year == spec.source_year)).any()
    covered = cars.index.isin(frame.item)
    total = 0
    for subset, selected in [(cars[covered], frame), (cars[~covered], None)]:
        if subset.empty:
            continue
        result = calculate(model, bundle, subset, selected, (20000, 50000),
                           "White", "İstanbul", {"White": "Beyaz"}, None, dict.fromkeys(DAMAGE))
        assert len(result) == 11 * (len(subset) if selected is None else len(selected))
        assert set(zip(result.yil, result.donanim)) == set(zip(subset.year, subset.variant))
        prices = result.price.to_numpy().reshape(-1, 11)
        assert np.isfinite(prices).all() and (prices > 0).all()
        assert (np.diff(prices, axis=1) <= 0).all()
        total += len(result)
    return np.array([1, len(cars), len(frame), sum(~covered), total])


def main():
    train, _ = split(data()[0], 42, .2)
    x, _, y, _, _ = load_split()
    d, j = catalog(train, x, y)
    menu = options(d, j)
    print(menu.brand.nunique(), menu.source.value_counts().to_dict(), flush=True)
    assert not menu.duplicated(["brand", "model", "year", "variant"]).any()
    groups = j.groupby(["brand", "model"]).groups
    counts = np.zeros(5, dtype=int)
    errors = []
    with ProcessPoolExecutor(max_workers=4, initializer=init,
                             initargs=(price_factors(d, j), damage_effect(x, y, j))) as pool:
        tasks = {}
        families = sorted(menu.groupby(["brand", "model"]), key=lambda pair: -len(pair[1]))
        for key, cars in families:
            idx = groups.get(key, [])
            tasks[pool.submit(check, cars, x.loc[idx], j.loc[idx])] = key
        for task in as_completed(tasks):
            try:
                counts += task.result()
            except Exception as exc:
                errors.append(tasks[task])
                print(tasks[task], exc.__cause__, flush=True)
            if counts[0] % 40 == 0:
                print(counts, flush=True)
    print("Series, trims, configurations, no engine, prices:", counts, "errors:", errors)
    assert not errors and counts[1] == len(menu)


if __name__ == "__main__":
    main()
