"""Train and compare regression models for daily bike rental demand."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
NUM = ["temp", "hum", "windspeed", "days_since_2011"]
CAT = ["season", "mnth", "weekday", "holiday", "workday", "weather"]
TARGET = "cnt"


def load():
    df = pd.read_csv(ROOT / "data" / "bike_daily.csv")
    return df.dropna(subset=NUM + CAT + [TARGET])


def main():
    df = load()
    X_train, X_test, y_train, y_test = train_test_split(df[NUM + CAT], df[TARGET], test_size=0.2, random_state=42)
    prep = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    # Choose the model by cross-validation on the training data only, then report test scores.
    results, pipes = {}, {}
    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        cv = cross_val_score(pipe, X_train, y_train, cv=KFold(5, shuffle=True, random_state=42), scoring="r2").mean()
        pred = pipe.fit(X_train, y_train).predict(X_test)
        results[name] = {"cv_r2": round(float(cv), 3), "test_r2": round(float(r2_score(y_test, pred)), 3),
                         "mae": round(float(mean_absolute_error(y_test, pred)), 1),
                         "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 1)}
        pipes[name] = pipe
    best = max(results, key=lambda n: results[n]["cv_r2"])
    joblib.dump(pipes[best], ROOT / "model.joblib")
    (ROOT / "metrics.json").write_text(json.dumps({"best": best, "results": results}, indent=2))
    print(pd.DataFrame(results).T)
    print("Best model:", best)


if __name__ == "__main__":
    main()
