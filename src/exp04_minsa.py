import os
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression as SkLogistic
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from modelos import DecisionTree, LogisticRegression

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos")
RAW = os.path.join(DATA, "crudo")
SEED = 42
TEST_START = "2019-01-01"
MIN_CASES = 5  # un mes con menos de 5 casos nunca se cuenta como brote


# Casos confirmados y probables por provincia (4 primeros digitos del ubigeo) y mes.
def load_cases():
    df = pd.read_csv(f"{RAW}/minsa/datos_abiertos_vigilancia_dengue_2000_2025_0.csv",
                     usecols=["ano", "semana", "tipo_dx", "ubigeo"], dtype={"ubigeo": str})
    df = df[df.tipo_dx.isin(["C", "P"])]
    df["prov"] = df.ubigeo.str.zfill(6).str[:4]
    # la semana epidemiologica se pasa a fecha con el lunes de esa semana
    week = df.semana.clip(upper=52).astype(str).str.zfill(2)
    date = pd.to_datetime(df.ano.astype(str) + week + "1", format="%G%V%u")
    df["month"] = date.dt.to_period("M").dt.to_timestamp()
    months = pd.date_range("2000-01-01", "2025-12-01", freq="MS")
    table = df.groupby(["month", "prov"]).size().unstack(fill_value=0)
    return table.reindex(months, fill_value=0)


# Lluvia CHIRPS del mes por provincia, en mm.
def load_rain():
    df = pd.read_csv(f"{RAW}/chirps_adm.csv", usecols=["date", "adm_level", "PCODE", "rfh", "version"])
    df = df[df.adm_level == 2]
    df = df.sort_values("version").drop_duplicates(["date", "PCODE"])
    df["prov"] = df.PCODE.str[2:]
    df["month"] = pd.to_datetime(df.date).dt.to_period("M").dt.to_timestamp()
    return df.groupby(["month", "prov"]).rfh.sum().unstack()


# Anomalia mensual de temperatura del mar en Nino 1+2 y Nino 3.4 (NOAA, archivo semanal).
def load_enso():
    rows = []
    with open(f"{RAW}/wksst.txt") as f:
        for line in f:
            match = re.match(r"\s*(\d{2}[A-Z]{3}\d{4})((?:\s+\d+\.\d\s*-?\d+\.\d){4})", line)
            if match:
                pairs = re.findall(r"(\d+\.\d)\s*(-?\d+\.\d)", match.group(2))
                date = pd.to_datetime(match.group(1), format="%d%b%Y")
                rows.append([date, float(pairs[0][1]), float(pairs[2][1])])
    enso = pd.DataFrame(rows, columns=["date", "nino12", "nino34"]).set_index("date")
    return enso.resample("MS").mean()


CASE_COLS = ["cases_now", "cases_1", "cases_2", "cases_last_year"]
CLIMATE_COLS = ["rain_now", "rain_3m", "nino12", "nino34"]
SEASON_COLS = ["month_sin", "month_cos"]
FEATURE_SETS = {
    "cases": SEASON_COLS + CASE_COLS,
    "climate": SEASON_COLS + CLIMATE_COLS,
    "all": SEASON_COLS + CASE_COLS + CLIMATE_COLS,
}


# Una fila por provincia y mes t. Las variables se conocen en t; la etiqueta es si hay brote en t + h.
def build_table(cases, rain, enso, h, provinces):
    parts = []
    for prov in provinces:
        c = cases[prov]
        # brote: mas casos que el percentil 75 de los 60 meses anteriores (y al menos MIN_CASES)
        threshold = c.shift(1).rolling(60).quantile(0.75).clip(lower=MIN_CASES)
        outbreak = (c > threshold).astype(float).where(threshold.notna())

        t = pd.DataFrame(index=c.index)
        target_month = (c.index.month - 1 + h) % 12
        t["target_month"] = target_month
        t["month_sin"] = np.sin(2 * np.pi * target_month / 12)
        t["month_cos"] = np.cos(2 * np.pi * target_month / 12)

        log_c = np.log1p(c)
        t["cases_now"] = log_c
        t["cases_1"] = log_c.shift(1)
        t["cases_2"] = log_c.shift(2)
        t["cases_last_year"] = log_c.shift(12 - h)  # mismo mes que el objetivo, un ano antes

        # lluvia dividida entre la lluvia media de la provincia en entrenamiento
        r = rain[prov].reindex(c.index)
        r = r / r[r.index < TEST_START].mean()
        t["rain_now"] = r
        t["rain_3m"] = r.rolling(3).mean()

        e = enso.reindex(c.index)
        t["nino12"] = e.nino12
        t["nino34"] = e.nino34

        t["now_ratio"] = c / threshold  # para la persistencia
        t["y"] = outbreak.shift(-h)
        t["prov"] = prov
        parts.append(t.dropna())
    return pd.concat(parts)


def scores(y, prob):
    return {
        "AP": average_precision_score(y, prob),
        "AUC": roc_auc_score(y, prob),
        "F1": f1_score(y, prob > 0.5),
    }


# Provincias con dengue en al menos 5 anos del entrenamiento y con dato de lluvia.
def select_provinces(cases, rain):
    train_part = cases[cases.index < TEST_START]
    years_with_cases = (train_part > 0).groupby(train_part.index.year).any().sum()
    return [p for p in cases.columns if years_with_cases[p] >= 5 and p in rain.columns]


# Corre los modelos para h = 1..6 y devuelve una fila por (h, variables, modelo).
def run_experiment(cases, rain, enso):
    provinces = select_provinces(cases, rain)
    print("provincias:", len(provinces))

    rows = []
    for h in range(1, 7):
        table = build_table(cases, rain, enso, h, provinces)
        train = table[table.index < TEST_START]
        test = table[table.index >= TEST_START]
        y_train = train.y.values
        y_test = test.y.values
        print(f"h={h}: train {len(train)} filas, test {len(test)} filas, brotes en test {y_test.mean():.1%}")

        # climatologia: frecuencia de brote de esa provincia en ese mes durante el entrenamiento
        clim = train.groupby(["prov", "target_month"]).y.mean()
        p_clim = np.array([clim.get((p, m), y_train.mean()) for p, m in zip(test.prov, test.target_month)])
        rows.append({"h": h, "features": "-", "model": "climatology", **scores(y_test, p_clim)})

        # persistencia: si hoy ya hay muchos casos respecto al umbral, se espera brote
        p_pers = np.clip(test.now_ratio.values / 2, 0, 1)
        rows.append({"h": h, "features": "-", "model": "persistence", **scores(y_test, p_pers)})

        for name, cols in FEATURE_SETS.items():
            X_train = train[cols].values
            X_test = test[cols].values

            models = {
                "logistic": LogisticRegression(lr=0.1, epochs=2000),
                "tree": DecisionTree(max_depth=5, min_leaf=20),
                "sk_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
            }
            if name == "all":
                models["sk_logistic"] = SkLogistic(max_iter=2000)
                models["sk_tree"] = DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=20, random_state=SEED)

            for model_name, model in models.items():
                if model_name == "sk_logistic":
                    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-9
                    model.fit((X_train - mean) / std, y_train)
                    prob = model.predict_proba((X_test - mean) / std)[:, 1]
                elif model_name.startswith("sk_"):
                    model.fit(X_train, y_train)
                    prob = model.predict_proba(X_test)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    prob = model.predict_proba(X_test)
                rows.append({"h": h, "features": name, "model": model_name, **scores(y_test, prob)})
    return pd.DataFrame(rows)


def main():
    results = run_experiment(load_cases(), load_rain(), load_enso())
    results.to_csv(os.path.join(DATA, "exp04_resultados.csv"), index=False)
    pd.set_option("display.width", 200)
    print(results.pivot_table(index=["model", "features"], columns="h", values="AP").round(3).to_string())


if __name__ == "__main__":
    main()
