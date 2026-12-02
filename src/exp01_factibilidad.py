"""Experimento 1 (factibilidad): ¿los índices de El Niño ayudan a anticipar semanas de lluvia extrema?

Datos: NASA POWER diario (lluvia, temperatura, humedad; ~50 km) en 16 ciudades y SST semanal de NOAA.
Objetivo: lluvia semanal > percentil 90 de la ciudad (umbral calculado solo con el periodo de entrenamiento).
Partición temporal: entrenamiento hasta 2009, prueba 2010-2026.
"""
import glob
import io
import os
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "crudo")
ZONA = {"tumbes": "costa norte", "piura": "costa norte", "chulucanas": "costa norte", "chiclayo": "costa norte",
        "trujillo": "costa norte", "chimbote": "costa norte", "lima": "costa centro-sur", "ica": "costa centro-sur",
        "cajamarca": "sierra norte", "huaraz": "sierra centro", "huancayo": "sierra centro", "cusco": "sierra sur",
        "puno": "sierra sur", "arequipa": "sierra sur", "tarapoto": "selva", "iquitos": "selva"}
SPLIT = "2010-01-01"
SEED = 42


def load_sst():
    rows = []
    for line in open(f"{RAW}/wksst.txt"):
        m = re.match(r"\s*(\d{2}[A-Z]{3}\d{4})((?:\s+\d+\.\d\s*-?\d+\.\d){4})", line)
        if m:
            v = re.findall(r"(\d+\.\d)\s*(-?\d+\.\d)", m.group(2))
            rows.append([pd.to_datetime(m.group(1), format="%d%b%Y")] + [float(a) for _, a in v])
    return pd.DataFrame(rows, columns=["fecha", "n12", "n3", "n34", "n4"]).set_index("fecha")


def load_city(path):
    txt = open(path).read()
    df = pd.read_csv(io.StringIO(txt[txt.index("YEAR,DOY"):]))
    df["fecha"] = pd.to_datetime(df["YEAR"].astype(str), format="%Y") + pd.to_timedelta(df["DOY"] - 1, unit="D")
    df = df.set_index("fecha").replace(-999, np.nan)
    w = pd.DataFrame({"lluvia": df["PRECTOTCORR"].resample("W-WED").sum(min_count=5),
                      "temp": df["T2M"].resample("W-WED").mean(), "hum": df["RH2M"].resample("W-WED").mean()})
    return w.dropna()


def build(w, sst, h):
    d = w.join(sst, how="inner")
    woy = d.index.isocalendar().week.astype(float)
    X = pd.DataFrame(index=d.index)
    # el objetivo es la semana t+h, así que la estacionalidad se codifica para esa semana
    X["sin"] = np.sin(2 * np.pi * (woy + h) / 52)
    X["cos"] = np.cos(2 * np.pi * (woy + h) / 52)
    for k in range(4):
        X[f"lluvia_l{k}"] = d["lluvia"].shift(k)
    X["lluvia_m8"] = d["lluvia"].rolling(8).mean()
    X["temp"], X["hum"] = d["temp"], d["hum"]
    for c in ["n12", "n34"]:
        X[c] = d[c]
        X[f"{c}_d4"] = d[c] - d[c].shift(4)
        X[f"{c}_m12"] = d[c].rolling(12).mean()
    future = d["lluvia"].shift(-h)
    ok = X.notna().all(axis=1) & future.notna()
    return X[ok], future[ok], d["lluvia"][ok]


BASE = ["sin", "cos"]
LOCAL = BASE + [f"lluvia_l{k}" for k in range(4)] + ["lluvia_m8", "temp", "hum"]
ENSO = ["n12", "n12_d4", "n12_m12", "n34", "n34_d4", "n34_m12"]


def rf_prob(Xtr, ytr, Xte, cols):
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1).fit(Xtr[cols], ytr)
    return m.predict_proba(Xte[cols])[:, 1], dict(zip(cols, m.feature_importances_))


def main():
    sst = load_sst()
    print(f"SST semanal: {sst.index.min().date()} a {sst.index.max().date()}, {len(sst)} semanas")
    print(f"Anomalía Niño 1+2 más reciente: {sst['n12'].iloc[-1]:+.1f} °C; Niño 3.4: {sst['n34'].iloc[-1]:+.1f} °C")
    rows, imps = [], []
    for path in sorted(glob.glob(f"{RAW}/power_*.csv")):
        city = os.path.basename(path)[6:-4]
        w = load_city(path)
        for h in [1, 2, 3, 4]:
            X, fut, _ = build(w, sst, h)
            tr, te = X.index < SPLIT, X.index >= SPLIT
            thr = np.quantile(fut[tr], 0.90)
            y = (fut > thr).astype(int)
            if y[te].sum() < 5 or y[tr].sum() < 5:
                continue
            # líneas base: frecuencia histórica por semana del año (climatología) y persistencia
            woy = (X.index.isocalendar().week.astype(int).values + h - 1) % 52
            clim = pd.Series(y[tr].values).groupby(woy[tr]).mean()
            # suavizado circular de 5 semanas para no sobreajustar la climatología
            c = clim.reindex(range(52), fill_value=0).values
            c = np.convolve(np.r_[c[-2:], c, c[:2]], np.ones(5) / 5, mode="valid")
            p_clim = c[woy[te]]
            p_pers = (X.loc[te, "lluvia_l0"] > thr).astype(float).values * 0.8 + 0.1 * p_clim.mean()
            p_loc, _ = rf_prob(X[tr], y[tr], X[te], LOCAL)
            p_ens, imp = rf_prob(X[tr], y[tr], X[te], LOCAL + ENSO)
            yt = y[te].values
            bs = lambda p: brier_score_loss(yt, np.clip(p, 0, 1))
            rows.append({"ciudad": city, "zona": ZONA[city], "h": h, "umbral_mm": round(thr, 1), "pos_test": int(yt.sum()),
                         "n_test": len(yt), "AP_clim": average_precision_score(yt, p_clim),
                         "AP_pers": average_precision_score(yt, p_pers), "AP_local": average_precision_score(yt, p_loc),
                         "AP_enso": average_precision_score(yt, p_ens), "AUC_clim": roc_auc_score(yt, p_clim),
                         "AUC_local": roc_auc_score(yt, p_loc), "AUC_enso": roc_auc_score(yt, p_ens),
                         "BSS_local": 1 - bs(p_loc) / bs(p_clim), "BSS_enso": 1 - bs(p_ens) / bs(p_clim)})
            imps.append({"ciudad": city, "h": h, **imp})
    R = pd.DataFrame(rows)
    R["dAP_enso"] = R["AP_enso"] - R["AP_local"]
    out = os.path.join(RAW, "..", "exp01_resultados.csv")
    R.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print("\n== Por ciudad, anticipación de 2 semanas ==")
    print(R[R.h == 2][["ciudad", "zona", "umbral_mm", "pos_test", "AP_clim", "AP_pers", "AP_local", "AP_enso", "dAP_enso",
                      "BSS_local", "BSS_enso"]].round(3).to_string(index=False))
    print("\n== Promedio por zona y anticipación (AP = precisión media; BSS > 0 supera a la climatología) ==")
    print(R.groupby(["zona", "h"])[["AP_clim", "AP_pers", "AP_local", "AP_enso", "dAP_enso", "BSS_local", "BSS_enso"]]
          .mean().round(3).to_string())
    I = pd.DataFrame(imps).merge(R[["ciudad", "h", "zona"]], on=["ciudad", "h"])
    I["enso_total"] = I[ENSO].sum(axis=1)
    print("\n== Importancia total de las variables ENSO en el bosque (suma, 0 a 1) ==")
    print(I.groupby("zona")[["enso_total", "n12", "n12_m12", "n34", "n34_m12"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
