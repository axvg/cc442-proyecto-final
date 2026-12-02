"""Experimento 3 (factibilidad): ¿se puede anticipar un brote de dengue por provincia con 1 a 3 meses?

Datos: OpenDengue V1.3 (casos semanales por provincia, 2000-2023), lluvia CHIRPS por provincia y TSM de NOAA.
Objetivo: mes con brote = casos del mes > percentil 75 de los meses de esa provincia en el periodo de entrenamiento.
Partición temporal: entrenamiento 2000-2016, prueba 2017-2023.
"""
import os
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "crudo")
SEED, SPLIT = 42, "2017-01-01"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s).upper()).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z]", "", s)


def ubigeo_map():
    """(departamento, provincia) -> código de provincia, tomado de las fichas de DesInventar."""
    m, cur = {}, {}
    pat = re.compile(r"<(level1|name0|name1)>([^<]*)<")
    with open(f"{RAW}/desinventar/DI_export_per.xml", encoding="utf-8", errors="replace") as f:
        on = False
        for line in f:
            if line.startswith("<fichas>"):
                on = True
            elif line.startswith("</fichas>"):
                break
            if on:
                g = pat.search(line)
                if g:
                    cur[g.group(1)] = g.group(2)
                    if len(cur) == 3:
                        m[(norm(cur["name0"]), norm(cur["name1"]))] = cur["level1"]
                        cur = {}
                elif line.startswith("<TR>"):
                    cur = {}
    return m


def load_dengue():
    d = pd.read_csv(f"{RAW}/dengue/Temporal_extract_PAHO_V1_3.csv", low_memory=False)
    p = d[(d.adm_0_name == "PERU") & (d.S_res == "Admin2")].copy()
    p["mes"] = pd.to_datetime(p.calendar_start_date).dt.to_period("M").dt.to_timestamp()
    m = ubigeo_map()
    p["prov"] = [m.get((norm(a), norm(b))) for a, b in zip(p.adm_1_name, p.adm_2_name)]
    print(f"dengue: {len(p)} registros semanales, {p.adm_2_name.nunique()} provincias; sin código: {p.prov.isna().mean():.1%}")
    p = p.dropna(subset=["prov"])
    idx = pd.date_range("2000-01-01", "2023-12-01", freq="MS")
    return p.groupby(["mes", "prov"]).dengue_total.sum().unstack(fill_value=0).reindex(idx, fill_value=0)


def load_rain_monthly():
    df = pd.read_csv(f"{RAW}/chirps_adm.csv", usecols=["date", "adm_level", "PCODE", "rfh", "version"])
    df = df[(df.adm_level == 2) & (df.version != "forecast")].sort_values("version").drop_duplicates(["date", "PCODE"])
    df["prov"], df["mes"] = df.PCODE.str[2:], pd.to_datetime(df.date).dt.to_period("M").dt.to_timestamp()
    return df.groupby(["mes", "prov"]).rfh.sum().unstack()


def load_sst_monthly():
    rows = []
    with open(f"{RAW}/wksst.txt") as f:
        for line in f:
            g = re.match(r"\s*(\d{2}[A-Z]{3}\d{4})((?:\s+\d+\.\d\s*-?\d+\.\d){4})", line)
            if g:
                v = re.findall(r"(\d+\.\d)\s*(-?\d+\.\d)", g.group(2))
                rows.append([pd.to_datetime(g.group(1), format="%d%b%Y"), float(v[0][0]), float(v[0][1]), float(v[2][1])])
    s = pd.DataFrame(rows, columns=["f", "n12_abs", "n12", "n34"]).set_index("f")
    return s.resample("MS").mean()


CASOS = ["c0", "c1", "c2", "c_m6", "c_y1"]
CLIMA = ["ll0", "ll1", "ll2", "ll_m3"]
ENSO = ["n12_abs", "n12", "n12_l1", "n12_l2", "n34"]
EST = ["sin", "cos"]


def build(cases, rain, sst, h, provs):
    parts = []
    for p in provs:
        c = cases[p]
        thr = c[c.index < SPLIT].quantile(0.75)
        if thr < 5:                                # provincias con muy pocos casos antes de 2017
            continue
        X = pd.DataFrame(index=c.index)
        mes_obj = (c.index.month - 1 + h) % 12
        X["mes_obj"], X["sin"], X["cos"] = mes_obj, np.sin(2 * np.pi * mes_obj / 12), np.cos(2 * np.pi * mes_obj / 12)
        lc = np.log1p(c)
        X["c0"], X["c1"], X["c2"] = lc, lc.shift(1), lc.shift(2)
        X["c_m6"], X["c_y1"] = lc.rolling(6).mean(), lc.shift(12 - h)   # mismo mes objetivo, un año antes
        r = rain[p].reindex(c.index)
        rn = r / r[r.index < SPLIT].groupby(r[r.index < SPLIT].index.month).transform("mean").mean()
        X["ll0"], X["ll1"], X["ll2"], X["ll_m3"] = rn, rn.shift(1), rn.shift(2), rn.rolling(3).mean()
        s = sst.reindex(c.index)
        X["n12_abs"], X["n12"], X["n34"] = s.n12_abs, s.n12, s.n34
        X["n12_l1"], X["n12_l2"] = s.n12.shift(1), s.n12.shift(2)
        X["y"] = (c.shift(-h) > thr).astype(float).where(c.shift(-h).notna())
        X["prov"] = p
        parts.append(X.dropna())
    return pd.concat(parts)


def main():
    pd.set_option("display.width", 220)
    cases, rain, sst = load_dengue(), load_rain_monthly(), load_sst_monthly()
    provs = [p for p in cases.columns if p in rain.columns]
    print(f"provincias con dengue y lluvia: {len(provs)}; casos totales 2000-2023: {int(cases[provs].values.sum())}")
    rows, imps = [], {}
    for h in [1, 2, 3]:
        D = build(cases, rain, sst, h, provs)
        tr, te = D[D.index < SPLIT], D[D.index >= SPLIT]
        clim = tr.groupby(["prov", "mes_obj"]).y.mean()
        p_clim = np.array([clim.get((p, m), tr.y.mean()) for p, m in zip(te.prov, te.mes_obj)])
        p_pers = np.clip(te.c0.values / max(te.c0.max(), 1), 0, 1)       # persistencia: más casos hoy, más riesgo
        y = te.y.values
        bs = lambda q: brier_score_loss(y, np.clip(q, 0, 1))
        res = {"h_meses": h, "provincias": D.prov.nunique(), "n_test": len(te), "brotes_%": round(100 * y.mean(), 1),
               "AP_clim": average_precision_score(y, p_clim), "AP_pers": average_precision_score(y, p_pers)}
        for name, cols in [("casos", EST + CASOS), ("clima", EST + CLIMA + ENSO), ("casos+lluvia", EST + CASOS + CLIMA),
                           ("todo", EST + CASOS + CLIMA + ENSO)]:
            m = RandomForestClassifier(n_estimators=400, min_samples_leaf=10, random_state=SEED, n_jobs=-1).fit(tr[cols], tr.y)
            pr = m.predict_proba(te[cols])[:, 1]
            res[f"AP_{name}"], res[f"AUC_{name}"], res[f"BSS_{name}"] = average_precision_score(y, pr), roc_auc_score(y, pr), 1 - bs(pr) / bs(p_clim)
            if name == "todo":
                imps[h] = pd.Series(m.feature_importances_, cols).sort_values(ascending=False)
                te_p = te.assign(p=pr)
        rows.append(res)
        if h == 1:
            print(f"\ncosta norte, h=1, por año de prueba (AP del modelo completo / AP climatología / % brotes):")
            for yr, g in te_p[te_p.prov.str[:2].isin(["20", "24", "14"])].groupby(lambda t: t.year):
                if g.y.sum() > 0 and g.y.mean() < 1:
                    pc = np.array([clim.get((p, m), 0) for p, m in zip(g.prov, g.mes_obj)])
                    print(f"  {yr}: {average_precision_score(g.y, g.p):.2f} / {average_precision_score(g.y, pc):.2f} / {100 * g.y.mean():.0f}%")
    R = pd.DataFrame(rows)
    print("\n== Brote de dengue por provincia y mes (entrenamiento 2000-2016, prueba 2017-2023) ==")
    print(R[[c for c in R.columns if not c.startswith("AUC")]].round(3).to_string(index=False))
    print("\nAUC:", R[[c for c in R.columns if c.startswith("AUC") or c == "h_meses"]].round(3).to_string(index=False))
    print("\nImportancia de variables, modelo completo a 1 mes:")
    print(imps[1].round(3).to_string())
    R.to_csv(os.path.join(RAW, "..", "exp03_resultados.csv"), index=False)


if __name__ == "__main__":
    main()
