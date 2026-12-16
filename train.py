"""Train and compare auction-price estimators against confirmed CarBids sales."""
import argparse
import numpy as np
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["make", "model", "year", "auction", "damage", "location"]
TARGET = "final_bid_usd"
ROOT = Path(__file__).resolve().parent
US_STATES = set(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN "
    "MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split()
)


def normalize(value):
    return " ".join(str(value).casefold().split())


def load_sales(path):
    df = pd.read_csv(path, dtype=str)
    date_col = "sale_date" if "sale_date" in df else "sale_date_raw"
    required = set(FEATURES + [TARGET, "vin", "lot_number", date_col])
    if missing := required - set(df):
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    df["damage"] = df.damage.fillna("unknown").map(normalize).replace("", "unknown")
    df = df.dropna(subset=list(required)).copy()
    for col in ["make", "model", "auction", "location", "vin"]:
        df[col] = df[col].map(normalize)
    df["auction"] = df["auction"].replace({"iaai": "iaa"})
    if "location" in df:
        states = df["location"].str.extract(r",\s*([A-Za-z]{2})\s*$", expand=False).str.upper()
        df = df[states.isin(US_STATES)]
    for col in ["year", TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    df = df.dropna(subset=["date", "year", TARGET])
    df = df[df["year"].between(1950, pd.Timestamp.now().year + 1)
            & df["year"].mod(1).eq(0) & df[TARGET].between(1, 10_000_000)]
    df = df[df[["make", "model", "vin"]].ne("").all(axis=1)
            & df["auction"].isin(["copart", "iaa"])]
    return df.sort_values("date").drop_duplicates(["auction", "lot_number", "date"])


def train(csv_path, output=ROOT / "data" / "auction.joblib"):
    df = load_sales(csv_path)
    dates = sorted(df["date"].dt.normalize().unique())
    if len(df) < 30 or len(dates) < 5:
        raise ValueError("Need at least 30 clean sales across at least 5 dates. Use English or ISO sale dates.")
    first, second = dates[int(len(dates) * .65)], dates[int(len(dates) * .82)]
    third = dates[int(len(dates)*.91)]
    test = df[df.date >= third]
    cal = df[(df.date >= second) & (df.date < third) & ~df.vin.isin(test.vin)]
    if len(cal) < 20:
        raise ValueError("Need 20 independent calibration sales. Add more sale dates.")
    val = df[(df.date >= first) & (df.date < second) & ~df.vin.isin(pd.concat([cal.vin,test.vin]))]
    fit = df[(df.date < first) & ~df.vin.isin(pd.concat([val.vin, cal.vin, test.vin]))]
    if min(len(fit), len(val), len(test)) < 2:
        raise ValueError("Too few independent sales for chronological train, validation and test splits.")

    candidates = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Ridge regression": Ridge(),
        "Random forest": RandomForestRegressor(n_estimators=140, min_samples_leaf=2, random_state=42, n_jobs=2),
        "Histogram gradient boosting": HistGradientBoostingRegressor(random_state=42, min_samples_leaf=8),
    }
    metrics, pipelines = [], {}
    for name, estimator in candidates.items():
        # Dense encoding is needed only for histogram gradient boosting.
        dense = name == "Histogram gradient boosting"
        prep = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore", max_categories=96, min_frequency=2, sparse_output=not dense),
             ["make", "model", "auction", "damage", "location"]),
            ("year", StandardScaler(), ["year"]),
        ])
        pipeline = make_pipeline(prep, estimator).fit(fit[FEATURES], fit[TARGET])
        prediction = pipeline.predict(val[FEATURES]).clip(min=0)
        metrics.append({"model": name, "mae": float(mean_absolute_error(val[TARGET], prediction)),
                        "rmse": float(root_mean_squared_error(val[TARGET], prediction))})
        pipelines[name] = pipeline
    metrics.sort(key=lambda item: (item["mae"], item["rmse"]))
    winner = metrics[0]["model"]
    development = pd.concat([fit, val])
    pipeline = pipelines[winner].fit(development[FEATURES], development[TARGET])
    prediction = pipeline.predict(test[FEATURES]).clip(min=0)
    errors = np.abs(cal[TARGET].to_numpy() - pipeline.predict(cal[FEATURES]).clip(min=0))
    radius = float(np.sort(errors)[int(np.ceil(.8*(len(cal)+1)))-1])
    report = {"radius": radius, "coverage": float((abs(test[TARGET]-prediction)<=radius).mean()), "calibration":len(cal),"winner": winner, "validation": metrics, "test_mae": float(mean_absolute_error(test[TARGET], prediction)),
              "test_rmse": float(root_mean_squared_error(test[TARGET], prediction)),
              "test_r2": float(r2_score(test[TARGET], prediction)),
              "rows": {"train": len(fit), "validation": len(val), "test": len(test)}}
    support = development.groupby(FEATURES[:4]).size().to_dict()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"choices": {k: sorted(development[k].unique().tolist()) for k in FEATURES[4:]}, "pipeline": pipeline, "report": report, "support": support}, output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "auction.joblib")
    args = parser.parse_args()
    import json
    print(json.dumps(train(args.csv, args.output), indent=2))
