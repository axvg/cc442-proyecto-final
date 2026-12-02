"""Experimento 2: lluvia CHIRPS por provincia (decadal, 1981-2026), índices ENSO y eventos DesInventar.

A) Decadía con lluvia extrema (> p90 de la provincia en entrenamiento), 1 a 3 decadías de anticipación.
B) Ocurrencia de inundación / huaico / lluvias por provincia y decadía (DesInventar, 1981-2015).
C) Señal estacional: lluvia feb-abr por provincia frente a Niño 1+2 de enero.
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "crudo")
SEED = 42
DEP = {"01": "Amazonas", "02": "Ancash", "03": "Apurimac", "04": "Arequipa", "05": "Ayacucho", "06": "Cajamarca",
       "07": "Callao", "08": "Cusco", "09": "Huancavelica", "10": "Huanuco", "11": "Ica", "12": "Junin",
       "13": "La Libertad", "14": "Lambayeque", "15": "Lima", "16": "Loreto", "17": "Madre de Dios", "18": "Moquegua",
       "19": "Pasco", "20": "Piura", "21": "Puno", "22": "San Martin", "23": "Tacna", "24": "Tumbes", "25": "Ucayali"}
ZONAS = {"costa norte": ["24", "20", "14"], "costa centro": ["13", "02", "15"], "sierra sur": ["08", "21", "04", "03"],
         "sierra centro": ["12", "09", "05", "19"], "selva": ["16", "22", "25"]}


def load_rain():
    df = pd.read_csv(f"{RAW}/chirps_adm.csv", usecols=["date", "adm_level", "PCODE", "rfh", "version"])
    df = df[(df.adm_level == 2) & (df.version != "forecast")].copy()
    df = df.sort_values("version").drop_duplicates(["date", "PCODE"], keep="first")   # "final" antes que "prelim"
    df["prov"] = df["PCODE"].str[2:]
    df["date"] = pd.to_datetime(df["date"])
    return df.pivot(index="date", columns="prov", values="rfh").sort_index()


def load_sst_dekad(index):
    rows = []
    with open(f"{RAW}/wksst.txt") as f:
        for line in f:
            m = re.match(r"\s*(\d{2}[A-Z]{3}\d{4})((?:\s+\d+\.\d\s*-?\d+\.\d){4})", line)
            if m:
                v = re.findall(r"(\d+\.\d)\s*(-?\d+\.\d)", m.group(2))
                rows.append([pd.to_datetime(m.group(1), format="%d%b%Y"), float(v[0][0]), float(v[0][1]), float(v[2][1])])
    s = pd.DataFrame(rows, columns=["fecha", "n12_abs", "n12", "n34"]).set_index("fecha")
    daily = s.resample("D").interpolate()
    # valor del índice disponible al inicio de cada decadía (media de los 10 días previos: sin mirar el futuro)
    out = pd.DataFrame({c: [daily[c][d - pd.Timedelta(days=10):d - pd.Timedelta(days=1)].mean() for d in index]
                        for c in s.columns}, index=index)
    return out


def load_events():
    path = f"{RAW}/desinventar/DI_export_per.xml"
    recs, cur, on = [], {}, False
    pat = re.compile(r"<(level1|evento|fechano|fechames|fechadia)>([^<]*)<")
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("<fichas>"):
                on = True
            elif line.startswith("</fichas>"):
                break
            if not on:
                continue
            if line.startswith("<TR>") and cur:
                recs.append(cur)
                cur = {}
            m = pat.search(line)
            if m:
                cur[m.group(1)] = m.group(2)
    recs.append(cur)
    e = pd.DataFrame(recs).dropna(subset=["level1", "evento", "fechano"])
    for c in ["fechano", "fechames", "fechadia"]:
        e[c] = pd.to_numeric(e[c], errors="coerce")
    e = e[(e.fechames.between(1, 12)) & (e.fechano >= 1981)]
    e["fechadia"] = e["fechadia"].clip(1, 28).fillna(15)
    e["dek"] = pd.to_datetime(dict(year=e.fechano, month=e.fechames, day=np.where(e.fechadia <= 10, 1, np.where(e.fechadia <= 20, 11, 21))))
    return e


def metrics(y, p, p_ref):
    bs = lambda q: brier_score_loss(y, np.clip(q, 0, 1))
    return average_precision_score(y, p), roc_auc_score(y, p), 1 - bs(p) / bs(p_ref)


def clim_prob(y_tr, dek_tr, dek_te):
    c = pd.Series(y_tr).groupby(dek_tr).mean().reindex(range(36), fill_value=0).values
    c = np.convolve(np.r_[c[-1:], c, c[:1]], np.ones(3) / 3, mode="valid")
    return c[dek_te]


def features(rain_p, sst, h, extra=None):
    """Tabla de una provincia: predictores en t, objetivo en t+h."""
    idx = rain_p.index
    dek = ((idx.month - 1) * 3 + np.minimum((idx.day - 1) // 10, 2)).values
    X = pd.DataFrame(index=idx)
    X["dek_obj"] = (dek + h) % 36
    X["sin"], X["cos"] = np.sin(2 * np.pi * X["dek_obj"] / 36), np.cos(2 * np.pi * X["dek_obj"] / 36)
    for k in range(3):
        X[f"ll{k}"] = rain_p.shift(k)
    X["ll_m6"] = rain_p.rolling(6).mean()
    X["n12"], X["n12_abs"], X["n34"] = sst["n12"], sst["n12_abs"], sst["n34"]
    X["n12_d3"] = sst["n12"] - sst["n12"].shift(3)
    X["n12_m9"] = sst["n12"].rolling(9).mean()
    return X


LOCAL = ["sin", "cos", "ll0", "ll1", "ll2", "ll_m6"]
ENSO = ["n12", "n12_abs", "n34", "n12_d3", "n12_m9"]


def run_classif(rain, sst, target_fn, split, zonas, hs, etiqueta, humedos=None):
    rows = []
    for zona, deps in zonas.items():
        provs = [p for p in rain.columns if p[:2] in deps]
        for h in hs:
            parts = []
            for p in provs:
                X = features(rain[p], sst, h)
                y, scale = target_fn(p, h, X.index, split)
                if y is None:
                    continue
                for c in ["ll0", "ll1", "ll2", "ll_m6"]:
                    X[c] = X[c] / scale          # lluvia relativa al umbral de la provincia
                X["y"], X["prov"] = y, p
                parts.append(X.dropna())
            D = pd.concat(parts)
            if humedos is not None:
                D = D[D["dek_obj"].isin(humedos)]
            tr, te = D[D.index < split], D[D.index >= split]
            if te["y"].sum() < 10:
                continue
            p_clim = np.zeros(len(te))
            for p in te["prov"].unique():        # climatología por provincia
                a, b = tr[tr.prov == p], te["prov"].values == p
                p_clim[b] = clim_prob(a["y"].values, a["dek_obj"].values, te.loc[b, "dek_obj"].values)
            res = {"zona": zona, "h": h, "n_test": len(te), "pos_%": round(100 * te["y"].mean(), 1)}
            res["AP_clim"] = average_precision_score(te["y"], p_clim)
            for name, cols in [("local", LOCAL), ("enso", LOCAL + ENSO), ("solo_enso", ["sin", "cos"] + ENSO)]:
                m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=SEED, n_jobs=-1).fit(tr[cols], tr["y"])
                ap, auc, bss = metrics(te["y"].values, m.predict_proba(te[cols])[:, 1], p_clim)
                res[f"AP_{name}"], res[f"BSS_{name}"] = ap, bss
            lr = LogisticRegression(max_iter=500).fit(tr[["sin", "cos", "n12_abs"]], tr["y"])
            res["AP_logit_n12"] = average_precision_score(te["y"], lr.predict_proba(te[["sin", "cos", "n12_abs"]])[:, 1])
            rows.append(res)
    R = pd.DataFrame(rows)
    R["dAP"] = R["AP_enso"] - R["AP_local"]
    print(f"\n== {etiqueta} ==")
    print(R.round(3).to_string(index=False))
    return R


def main():
    pd.set_option("display.width", 250)
    rain = load_rain()
    sst = load_sst_dekad(rain.index)
    print(f"CHIRPS por provincia: {rain.shape[1]} provincias, {rain.index.min().date()} a {rain.index.max().date()}, {len(rain)} decadías")

    # control de calidad: años de El Niño en Piura (provincia 2001) y Tumbes (2401)
    yr = rain.groupby(rain.index.year).sum()
    for p, n in [("2001", "Piura"), ("2401", "Tumbes"), ("1401", "Chiclayo"), ("0801", "Cusco")]:
        v = yr[p]
        print(f"  {n:9s} anual mm: 1983={v[1983]:.0f} 1998={v[1998]:.0f} 2017={v[2017]:.0f} 2023={v[2023]:.0f} mediana={v.median():.0f}")

    # ---------- C) señal estacional ----------
    fma = rain[rain.index.month.isin([2, 3, 4])].groupby(lambda t: t.year).sum()
    jan = sst[sst.index.month == 1].groupby(lambda t: t.year)["n12_abs"].mean()
    yrs = fma.index.intersection(jan.index)
    yrs = yrs[yrs <= 2026]
    corr = fma.loc[yrs].corrwith(jan.loc[yrs], method="spearman")
    by_dep = corr.groupby(corr.index.str[:2]).mean().rename(index=DEP).sort_values(ascending=False)
    print("\n== C) Spearman: lluvia feb-abr de la provincia vs TSM Niño 1+2 de enero (promedio por departamento) ==")
    print(pd.concat([by_dep.head(8), by_dep.tail(6)]).round(2).to_string())
    c2 = fma.loc[[y for y in yrs if y not in (1983, 1998)]].corrwith(jan.loc[[y for y in yrs if y not in (1983, 1998)]], method="spearman")
    for d in ["24", "20", "14"]:
        print(f"  {DEP[d]}: con todos los años {corr[corr.index.str[:2] == d].mean():.2f}; sin 1983 y 1998 {c2[c2.index.str[:2] == d].mean():.2f}")

    # ---------- A) decadía extrema ----------
    def tgt_rain(p, h, idx, split):
        fut = rain[p].shift(-h)
        thr = fut[fut.index < split].quantile(0.90)
        if not thr > 0:
            return None, None
        return (fut > thr).astype(float).where(fut.notna()), thr

    hum = [d % 36 for d in range(33, 36 + 12)]          # decadías de diciembre a abril
    RA = run_classif(rain, sst, tgt_rain, "2010-01-01", ZONAS, [1, 2, 3], "A) Decadía con lluvia > p90, temporada dic-abr; entrenamiento 1981-2009, prueba 2010-2026", hum)

    # prueba de estabilidad: sin El Niño 1983 ni 1998 en entrenamiento (costa norte)
    rain_s = rain.copy()
    mask = ((rain_s.index >= "1982-09-01") & (rain_s.index <= "1983-08-31")) | ((rain_s.index >= "1997-09-01") & (rain_s.index <= "1998-08-31"))

    def tgt_rain_s(p, h, idx, split):
        y, thr = tgt_rain(p, h, idx, split)
        if y is None:
            return None, None
        y = y.copy()
        y[mask] = np.nan
        return y, thr
    run_classif(rain, sst, tgt_rain_s, "2010-01-01", {"costa norte": ZONAS["costa norte"]}, [1, 2, 3],
                "A2) Igual, quitando 1982-83 y 1997-98 del entrenamiento (costa norte)", hum)

    # ---------- B) eventos DesInventar ----------
    ev = load_events()
    tipos = ev["evento"].value_counts()
    print("\n== B) DesInventar 1981-2015: tipos de evento más frecuentes ==")
    print(tipos.head(12).to_string())
    hidro = ev[ev["evento"].str.contains("Inundaci|Huayco|Aluvi|Lluvia|Avenida|Deslizamiento", regex=True, na=False)]
    print(f"eventos hidrometeorológicos: {len(hidro)}; por año (muestra): " +
          ", ".join(f"{y}:{n}" for y, n in hidro.groupby('fechano').size().loc[[1983, 1990, 1998, 2003, 2010, 2015]].items()))
    occ = hidro.groupby(["dek", "level1"]).size().unstack(fill_value=0)
    occ = occ.reindex(index=rain.index[rain.index <= "2015-12-21"], columns=rain.columns, fill_value=0).fillna(0)

    def tgt_ev(p, h, idx, split):
        y = (occ[p].shift(-h) > 0).astype(float).reindex(idx)
        y[idx > "2015-12-21"] = np.nan
        scale = rain[p][rain.index < split].quantile(0.90)
        if occ[p].sum() < 5 or not scale > 0:
            return None, None
        return y, scale
    run_classif(rain, sst, tgt_ev, "2006-01-01", ZONAS, [0, 1, 2],
                "B) Decadía con al menos un evento (inundación, huaico, lluvias, deslizamiento); entrenamiento 1981-2005, prueba 2006-2015; h=0 es la misma decadía", hum)


if __name__ == "__main__":
    main()
