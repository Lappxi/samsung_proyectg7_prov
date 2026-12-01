from pathlib import Path
import numpy as np
import pandas as pd
import os

def buscar_archivos_impacto(base_dir: Path) -> list[Path]:
  # Busca archivos CSV de impacto en subcarpetas
  raiz_datos = base_dir / "datos_extraidos"
  if not raiz_datos.exists():
    raiz_datos = base_dir
  return sorted(raiz_datos.rglob("impacto_consolidado_*.csv"))


def resolver_estaciones_evento(carpeta_evento: Path) -> Path | None:
  # Busca el archivo de estaciones más adecuado para un evento dado, priorizando ciertos nombres y ubicaciones.
  candidatos_prioritarios = [
      carpeta_evento / "3_Recording_Stations" / "Stations_USGS.csv",
      carpeta_evento / "3_Recording_Stations" / "Stations_Unique.csv",
      carpeta_evento / "Stations_USGS.csv",
      carpeta_evento / "Stations_Unique.csv",
  ]
  for ruta in candidatos_prioritarios:
    if ruta.exists():
      return ruta

  return None


def haversine_km(lat1, lon1, lat2, lon2):
  """Distancia en km entre coordenadas (lat1, lon1) y (lat2, lon2)."""
  r_tierra_km = 6371.0
  p1, p2 = np.radians(lat1), np.radians(lat2)
  dp = np.radians(lat2 - lat1)
  dl = np.radians(lon2 - lon1)
  a = (
      np.sin(dp / 2.0) ** 2
      + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
  )
  return 2.0 * r_tierra_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _detectar_columna(df: pd.DataFrame, candidatos: list[str]) -> str | None:
  """Busca la primera columna coincidente sin importar mayúsculas/minúsculas."""
  mapa = {str(c).strip().lower(): c for c in df.columns}
  for cand in candidatos:
    if cand.lower() in mapa:
      return mapa[cand.lower()]
  return None


def preparar_estaciones(stations_path: Path) -> pd.DataFrame:
  """Carga Stations_Unique.csv y normaliza columnas de coordenadas, PGA y Vs30."""
  st = pd.read_csv(stations_path)

  col_lat = _detectar_columna(st, ["latitude", "lat", "y", "station_lat"])
  col_lon = _detectar_columna(
      st, ["longitude", "lon", "lng", "long", "x", "station_lon"]
  )
  col_pga = _detectar_columna(
    st,
    [
        "pga_value",
        "pga",
        "pga_g",
        "pga(g)",
        "pga (g)",
        "pga_cm_s2",
        "max_pga",
    ],
)
  col_vs30 = _detectar_columna(st, ["vs30", "vs30_ms", "vs_30", "site_vs30"])
  col_id = _detectar_columna(
      st, ["station_code", "station", "station_id", "code", "name", "id"]
  )

  if not col_lat or not col_lon:
    raise ValueError(
        f"No se encontraron columnas de lat/lon en {stations_path}. "
        f"Columnas disponibles: {list(st.columns)}"
    )

  out = pd.DataFrame({
      "ESTACION_ID": (
          st[col_id].astype(str)
          if col_id
          else [f"ST_{i}" for i in range(len(st))]
      ),
      "ST_LAT": pd.to_numeric(st[col_lat], errors="coerce"),
      "ST_LON": pd.to_numeric(st[col_lon], errors="coerce"),
      "PGA": (
          pd.to_numeric(st[col_pga], errors="coerce") if col_pga else np.nan
      ),
      "VS30": (
          pd.to_numeric(st[col_vs30], errors="coerce") if col_vs30 else np.nan
      ),
  })
  return out.dropna(subset=["ST_LAT", "ST_LON"]).reset_index(drop=True)


def asociar_estacion_mas_cercana(
    df_loc: pd.DataFrame, df_estaciones: pd.DataFrame
) -> pd.DataFrame:
  """Asigna a cada localidad con (latitude, longitude) la estación más cercana por Haversine."""
  df = df_loc.copy()
  col_lat = _detectar_columna(df, ["latitude", "lat"])
  col_lon = _detectar_columna(df, ["longitude", "lon", "lng"])

  if not col_lat or not col_lon:
    raise ValueError(
        "El DataFrame de localidades debe tener columnas de latitud y longitud"
        " ('latitude', 'longitude')."
    )

  loc_lat = pd.to_numeric(df[col_lat], errors="coerce").to_numpy()
  loc_lon = pd.to_numeric(df[col_lon], errors="coerce").to_numpy()

  st_lat = df_estaciones["ST_LAT"].to_numpy()[None, :]
  st_lon = df_estaciones["ST_LON"].to_numpy()[None, :]

  # Matriz de distancias (n_localidades x n_estaciones) en km
  dist_matrix = haversine_km(
      loc_lat[:, None], loc_lon[:, None], st_lat, st_lon
  )

  dist_min = []
  est_id = []
  pga_cercano = []
  vs30_cercano = []

  for i in range(len(df)):
    if np.isnan(loc_lat[i]) or np.isnan(loc_lon[i]) or len(df_estaciones) == 0:
      dist_min.append(np.nan)
      est_id.append(pd.NA)
      pga_cercano.append(np.nan)
      vs30_cercano.append(np.nan)
      continue

    idx_min = int(np.argmin(dist_matrix[i]))
    dist_min.append(float(dist_matrix[i, idx_min]))
    est_id.append(df_estaciones.loc[idx_min, "ESTACION_ID"])
    pga_cercano.append(df_estaciones.loc[idx_min, "PGA"])
    vs30_cercano.append(df_estaciones.loc[idx_min, "VS30"])

  df["DIST_ESTACION_KM"] = dist_min
  df["ESTACION_CERCANA"] = est_id
  df["PGA_ESTACION"] = pga_cercano
  df["VS30_ESTACION"] = vs30_cercano
  return df


def calcular_risk_score(
    df_asociado: pd.DataFrame,
    pesos: tuple[float, float, float] = (0.45, 0.35, 0.20),
    escala_dist_km: float = 25.0,
    escala_pga: float = 0.50,
    pga_en_cm_s2: bool = False,
) -> pd.DataFrame:
  """Calcula un score de riesgo [0-100] usando distancia a la estación más cercana, PGA y Vs30."""
  w_pga, w_vs30, w_dist = pesos
  df = df_asociado.copy()

  pga_vals = df["PGA_ESTACION"].astype(float)
  if pga_en_cm_s2:
    pga_vals = pga_vals / 980.665

  # Cercanía a la estación más cercana (1 cerca -> decae con distancia)
  df["SCORE_CERCANIA"] = np.exp(-df["DIST_ESTACION_KM"] / escala_dist_km)
  # Mayor PGA -> mayor demanda sísmica
  df["SCORE_PGA"] = 1.0 - np.exp(-pga_vals.fillna(0.0) / escala_pga)
  # Menor Vs30 -> suelo más blando / mayor amplificación
  df["SCORE_VS30"] = np.clip(
      (760.0 - df["VS30_ESTACION"].fillna(760.0)) / (760.0 - 150.0), 0.0, 1.0
  )

  df["RISK_SCORE"] = 100.0 * (
      w_pga * df["SCORE_PGA"]
      + w_vs30 * df["SCORE_VS30"]
      + w_dist * df["SCORE_CERCANIA"]
  )
  return df.sort_values("RISK_SCORE", ascending=False).reset_index(drop=True)


def procesar_evento(
    impacto_path: Path, pga_en_cm_s2: bool = False
) -> Path | None:
  """Calcula el risk score para un archivo de impacto y lo guarda en su carpeta."""
  carpeta_evento = impacto_path.parent
  stations_path = resolver_estaciones_evento(carpeta_evento)

  if stations_path is None:
    print(
        f"[AVISO] Sin archivo de estaciones en {carpeta_evento}; se omite"
        f" {impacto_path.name}"
    )
    return None

  df_imp = pd.read_csv(impacto_path)
  col_lat = _detectar_columna(df_imp, ["latitude", "lat"])
  col_lon = _detectar_columna(df_imp, ["longitude", "lon", "lng"])
  if not col_lat or not col_lon:
    print(
        f"[AVISO] {impacto_path.name} no tiene columnas de latitud/longitud;"
        " se omite"
    )
    return None

  df_st = preparar_estaciones(stations_path)
  if df_st.empty:
    print(
        f"[AVISO] Sin estaciones válidas en {stations_path}; se omite"
        f" {impacto_path.name}"
    )
    return None

  df_asoc = asociar_estacion_mas_cercana(df_imp, df_st)
  df_scored = calcular_risk_score(df_asoc, pga_en_cm_s2=pga_en_cm_s2)

  nombre_limpio = impacto_path.stem.replace("impacto_consolidado_", "")
  salida_csv = carpeta_evento / f"risk_score_{nombre_limpio}.csv"
  df_scored.to_csv(salida_csv, index=False)
  print(f"[OK] {salida_csv}  (estaciones: {stations_path.name})")
  return salida_csv


if __name__ == "__main__":
  base_dir = Path(__file__).resolve().parent
  archivos_impacto = buscar_archivos_impacto(base_dir)

  if not archivos_impacto:
    raise FileNotFoundError(
        f"No se encontraron archivos 'impacto_consolidado_*.csv' en {base_dir}"
    )

  generados = []
  for imp_path in archivos_impacto:
    try:
      res = procesar_evento(imp_path)
      if res is not None:
        generados.append(res)
    except Exception as exc:
      print(f"[ERROR] Falló {imp_path}: {exc}")

  print(f"\nTotal de tablas de riesgo generadas: {len(generados)}")