"""Autofill from actual training configurations, never from test vehicles."""
import pandas as pd

TECH = ["yakit_tipi","vites_tipi","kasa_tipi","motor_hacmi","motor_gucu"]


def available(family, year):
    distance = (family.yil-year).abs()
    nearest = family[distance==distance.min()]
    return nearest if distance.min()<=2 else family.iloc[:0]


def variants(frame):
    return frame.model.value_counts().index.tolist()


def configuration(frame, variant):
    subset = frame if variant is None else frame[frame.model==variant]
    if subset.empty:
        return {name:None for name in TECH}
    # Keep a real combination together. Break frequency ties by completeness.
    counts = subset.groupby(TECH,dropna=False).size().reset_index(name="count")
    counts["known"] = counts[TECH].notna().sum(axis=1)
    top = counts.sort_values(["count","known"],ascending=False).iloc[0]
    result = {name:None if pd.isna(top[name]) else top[name] for name in TECH}
    if result["yakit_tipi"] == "Elektrik":
        result["motor_hacmi"] = None
    return result


def matching(frame, row):
    selected = row.iloc[0]
    if pd.notna(selected.model):
        frame = frame[frame.model==selected.model]
    for field in TECH:
        if pd.notna(selected[field]):
            frame = frame[frame[field]==selected[field]]
    return frame


def examples(frame, year, km):
    return (frame.assign(year_diff=(frame.yil-year).abs(),km_diff=(frame.kilometre-km).abs())
            .sort_values(["year_diff","km_diff"]).head(5))
