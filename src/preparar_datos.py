import os

from exp04_minsa import DATA, load_cases, load_enso, load_rain

# Guarda tablas chicas por provincia y mes para que el notebook corra en Colab sin los archivos crudos.
out = os.path.join(DATA, "procesado")
os.makedirs(out, exist_ok=True)
load_cases().to_csv(os.path.join(out, "casos_mes.csv"), index_label="month")
load_rain().to_csv(os.path.join(out, "lluvia_mes.csv"), index_label="month")
load_enso().to_csv(os.path.join(out, "enso_mes.csv"), index_label="month")
print(os.listdir(out))

# Nombre de cada provincia, para los graficos.
import pandas as pd
from exp04_minsa import RAW
df = pd.read_csv(f"{RAW}/minsa/datos_abiertos_vigilancia_dengue_2000_2025_0.csv",
                 usecols=["departamento", "provincia", "ubigeo"], dtype={"ubigeo": str})
df["prov"] = df.ubigeo.str.zfill(6).str[:4]
names = df.drop_duplicates("prov")[["prov", "departamento", "provincia"]].sort_values("prov")
names.to_csv(os.path.join(out, "provincias.csv"), index=False)
