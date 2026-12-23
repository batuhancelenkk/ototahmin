"""Switch through every brand in a single Streamlit session."""
import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_split
from src.market import project


def main():
    x, _, y, _, _ = load_split()
    names = dict(zip(project(x, y).brand, x.marka))
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    assert not app.exception
    assert set(names.values()) == set(app.selectbox(key="dec_brand").options)
    count = 0
    for brand, label in sorted(names.items()):
        app.selectbox(key="dec_brand").select(brand).run()
        assert not app.exception and "range_result" not in app.session_state, label
        button = app.button(key="range_submit")
        assert not button.disabled, label
        button.click().run()
        assert not app.exception and not app.error, label
        result = app.session_state["range_result"]
        assert set(result.marka) == {label}, label
        assert result.price.gt(0).all() and np.isfinite(result.price).all(), label
        if app.toggle[0].value:
            for field in ("motor_hacmi", "motor_gucu"):
                values = result[field].dropna()
                if len(values) == len(result):
                    assert app.number_input(key="lo_"+field).value == values.min(), label
                    assert app.number_input(key="hi_"+field).value == values.max(), label
                else:
                    assert "lo_"+field not in app.session_state, label
        count += 1
        print(count, label, result.seri.iloc[0], result.yil.iloc[0], round(result.price.mean()), flush=True)
    assert count == 76


if __name__ == "__main__":
    main()
