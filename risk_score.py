<<<<<<< HEAD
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
=======
# Grupo 7
# Modulo de calculo del risk score por evento sismico.
#
# Genera un archivo risk_score_{nombre_evento}.csv dentro de la carpeta de cada
# terremoto en datos_extraidos, usando:
#   - distancia de cada zona a la estacion de medicion mas cercana
#   - PGA (aceleracion pico) de esa estacion
#   - Vs30 (velocidad de onda de corte) de esa estacion
#
# El modulo tolera eventos sin estaciones, sin coordenadas o con archivos CSV
# incompletos: en esos casos avisa y continua con el resto de eventos en lugar
# de abortar todo el proceso.

import os
from pathlib import Path

import numpy as np
import pandas as pd

# Constante configurable (misma variable que usa file_handler.py)
OUTPUT_FOLDER = os.environ.get('QUAKE_OUTPUT_FOLDER', 'datos_extraidos')


# Utilidades

# Input  : base_dir (Path | None)
# Output : Path -> carpeta raiz de datos_extraidos
def resolver_raiz_datos(base_dir=None) -> Path:
  # file_handler.py resuelve OUTPUT_FOLDER relativo al directorio de trabajo,
  # por lo que aqui se usa el mismo criterio para no generar los risk scores
  # en una carpeta distinta a la que se acaba de consolidar.
  base = Path(base_dir) if base_dir is not None else Path.cwd()
  raiz = Path(OUTPUT_FOLDER)
  if not raiz.is_absolute():
    raiz = base / raiz
  return raiz


# Input  : path (Path)
# Output : DataFrame
# Lee un CSV tolerando codificaciones y archivos vacios
def leer_csv_seguro(path: Path) -> pd.DataFrame:
  intentos = (
      {},
      {"encoding": "utf-8-sig"},
      {"encoding": "latin-1"},
      {"on_bad_lines": "skip"},
  )
  ultimo_error = None
  for extra in intentos:
    try:
      return pd.read_csv(path, low_memory=False, **extra)
    except pd.errors.EmptyDataError:
      return pd.DataFrame()
    except UnicodeDecodeError as exc:
      ultimo_error = exc
    except (pd.errors.ParserError, ValueError) as exc:
      ultimo_error = exc
    except OSError as exc:
      ultimo_error = exc
      break

  print(f"[AVISO] No se pudo leer {path}: {ultimo_error}")
  return pd.DataFrame()


# Input  : base_dir (Path | None)
# Output : list[Path] -> archivos impacto_consolidado_*.csv de cada evento
def buscar_archivos_impacto(base_dir=None) -> list[Path]:
  raiz_datos = resolver_raiz_datos(base_dir)
  if not raiz_datos.exists():
    raiz_datos = Path(base_dir) if base_dir is not None else raiz_datos

  archivos = [
      path
      for path in raiz_datos.rglob("impacto_consolidado_*.csv")
      if path.name != "impacto_consolidado_normalizado.csv"
  ]
  return sorted(archivos)


# Input  : df (DataFrame), candidatos (list[str])
# Output : nombre real de la primera columna coincidente o None
# Busca la primera columna coincidente sin importar mayusculas/minusculas
def _detectar_columna(df: pd.DataFrame, candidatos: list[str]) -> str | None:
  mapa = {str(c).strip().lower(): c for c in df.columns}
  for cand in candidatos:
    if cand.lower() in mapa:
      return mapa[cand.lower()]
  return None


# Input  : df (DataFrame)
# Output : (nombre_columna_lat, nombre_columna_lon) o (None, None)
def _detectar_coordenadas(df: pd.DataFrame) -> tuple[str | None, str | None]:
  col_lat = _detectar_columna(
      df, ["latitude", "lat", "st_lat", "station_lat", "y"]
  )
  col_lon = _detectar_columna(
      df, ["longitude", "lon", "lng", "long", "st_lon", "station_lon", "x"]
  )
  return col_lat, col_lon


# Input  : carpeta_evento (Path)
# Output : (lat, lon) del epicentro - (nan, nan) si no esta disponible
def leer_coordenadas_evento(carpeta_evento: Path) -> tuple[float, float]:
  info_path = carpeta_evento / "earthquake_information.csv"
  if not info_path.exists():
    return np.nan, np.nan

  df = leer_csv_seguro(info_path)
  if df.empty or df.shape[1] < 2:
    return np.nan, np.nan

  info = {
      str(row.iloc[0]).strip(): row.iloc[1]
      for _, row in df.iterrows()
  }

  def lookup(keys):
    for key in keys:
      if key not in info:
        continue
      try:
        value = float(str(info[key]).strip())
      except (TypeError, ValueError):
        continue
      if np.isfinite(value):
        return value
    return np.nan

  lat = lookup(
      ("Latitude (decimal degrees)", "Latitude", "LATITUDE", "lat")
  )
  lon = lookup(
      ("Longitude (decimal degrees)", "Longitude", "LONGITUDE", "lon")
  )
  return lat, lon


# Input  : stations_path (Path)
# Output : DataFrame normalizado con ESTACION_ID, ST_LAT, ST_LON, PGA y VS30
def preparar_estaciones(stations_path: Path) -> pd.DataFrame:
  st = leer_csv_seguro(stations_path)
  columnas = ["ESTACION_ID", "ST_LAT", "ST_LON", "PGA", "VS30"]

  if st.empty:
    return pd.DataFrame(columns=columnas)

  col_lat, col_lon = _detectar_coordenadas(st)
  if not col_lat or not col_lon:
    return pd.DataFrame(columns=columnas)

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
          "pga_value_v",
          "pga_value_1",
          "pga_value_2",
      ],
  )
  col_vs30 = _detectar_columna(
      st, ["vs30", "vs30_ms", "vs30_m_s", "vs_30", "site_vs30"]
  )
  col_id = _detectar_columna(
      st,
      [
          "station_code",
          "station_id",
          "station",
          "code",
          "name",
          "station_name",
          "id",
      ],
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
          pd.to_numeric(st[col_pga], errors="coerce")
          if col_pga
          else np.nan
      ),
      "VS30": (
          pd.to_numeric(st[col_vs30], errors="coerce")
          if col_vs30
          else np.nan
      ),
  })

  # Descarta filas sin coordenadas validas
  valido = (
      out["ST_LAT"].between(-90, 90)
      & out["ST_LON"].between(-180, 180)
  )
  return out[valido].reset_index(drop=True)


# Input  : carpeta_evento (Path)
# Output : Path | None -> archivo de estaciones valido para el evento
# Busca el archivo de estaciones mas adecuado. Prioriza USGS y Unique, pero
# acepta cualquier proveedor (AFAD, INGV, CSN, ...) y, como respaldo, los
# archivos de estaciones generados por OpenQuake.
def resolver_estaciones_evento(carpeta_evento: Path) -> Path | None:
  candidatos: list[Path] = []

  def agregar(path: Path):
    if path.exists() and path not in candidatos:
      candidatos.append(path)

  rec_dir = carpeta_evento / "3_Recording_Stations"
  for nombre in ("Stations_USGS.csv", "Stations_Unique.csv"):
    agregar(rec_dir / nombre)
    agregar(carpeta_evento / nombre)

  if rec_dir.exists():
    for path in sorted(rec_dir.glob("Stations_*.csv")):
      agregar(path)
    for path in sorted(rec_dir.glob("*.csv")):
      agregar(path)

  gmf_dir = carpeta_evento / "4_OpenQuake_gmfs"
  for nombre in ("site_model_stations.csv", "stationlist_all.csv"):
    agregar(gmf_dir / nombre)

  for path in candidatos:
    estaciones = preparar_estaciones(path)
    if not estaciones.empty:
      return path
>>>>>>> refs/remotes/origin/main

  return None


<<<<<<< HEAD
=======
# Input  : (lat1, lon1, lat2, lon2) en grados
# Output : distancia en km
>>>>>>> refs/remotes/origin/main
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


<<<<<<< HEAD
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
=======
# Input  : df_loc (DataFrame), df_estaciones (DataFrame)
# Output : DataFrame con DIST_ESTACION_KM, ESTACION_CERCANA, PGA_ESTACION, VS30_ESTACION
# Asigna a cada localidad con (latitude, longitude) la estacion mas cercana
def asociar_estacion_mas_cercana(
    df_loc: pd.DataFrame, df_estaciones: pd.DataFrame
) -> pd.DataFrame:
  df = df_loc.copy()

  columnas = [
      "DIST_ESTACION_KM",
      "ESTACION_CERCANA",
      "PGA_ESTACION",
      "VS30_ESTACION",
  ]

  if df.empty:
    for col in columnas:
      df[col] = pd.Series(dtype="float64")
    return df

  col_lat, col_lon = _detectar_coordenadas(df)
  if not col_lat or not col_lon:
    for col in columnas:
      df[col] = np.nan
    return df
>>>>>>> refs/remotes/origin/main

  loc_lat = pd.to_numeric(df[col_lat], errors="coerce").to_numpy()
  loc_lon = pd.to_numeric(df[col_lon], errors="coerce").to_numpy()

<<<<<<< HEAD
=======
  if df_estaciones.empty:
    df["DIST_ESTACION_KM"] = np.nan
    df["ESTACION_CERCANA"] = pd.NA
    df["PGA_ESTACION"] = np.nan
    df["VS30_ESTACION"] = np.nan
    return df

>>>>>>> refs/remotes/origin/main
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
<<<<<<< HEAD
    if np.isnan(loc_lat[i]) or np.isnan(loc_lon[i]) or len(df_estaciones) == 0:
=======
    if np.isnan(loc_lat[i]) or np.isnan(loc_lon[i]):
>>>>>>> refs/remotes/origin/main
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


<<<<<<< HEAD
=======
# Input  : df_asociado (DataFrame), pesos, escalas, pga_en_cm_s2
# Output : DataFrame con SCORE_* y RISK_SCORE ordenado de mayor a menor
>>>>>>> refs/remotes/origin/main
def calcular_risk_score(
    df_asociado: pd.DataFrame,
    pesos: tuple[float, float, float] = (0.45, 0.35, 0.20),
    escala_dist_km: float = 25.0,
    escala_pga: float = 0.50,
    pga_en_cm_s2: bool = False,
<<<<<<< HEAD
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
=======
    auto_detectar_unidades_pga: bool = True,
) -> pd.DataFrame:
  """Calcula un score de riesgo [0-100] usando distancia, PGA y Vs30."""
  w_pga, w_vs30, w_dist = pesos
  df = df_asociado.copy()

  if df.empty:
    for col in ("SCORE_CERCANIA", "SCORE_PGA", "SCORE_VS30", "RISK_SCORE"):
      df[col] = pd.Series(dtype="float64")
    return df

  dist = pd.to_numeric(
      df.get("DIST_ESTACION_KM", pd.Series(np.nan, index=df.index)),
      errors="coerce",
  )
  pga_vals = pd.to_numeric(
      df.get("PGA_ESTACION", pd.Series(np.nan, index=df.index)),
      errors="coerce",
  )
  vs30 = pd.to_numeric(
      df.get("VS30_ESTACION", pd.Series(np.nan, index=df.index)),
      errors="coerce",
  )

  # Algunos archivos expresan PGA en cm/s2 y otros en g. Si los valores son
  # demasiado altos para estar en g, se convierten automaticamente.
  mediana_pga = pga_vals.dropna().median()
  if pga_en_cm_s2 or (
      auto_detectar_unidades_pga
      and pd.notna(mediana_pga)
      and mediana_pga > 20.0
  ):
    pga_vals = pga_vals / 980.665

  # Cercania a la estacion mas cercana (1 cerca -> decae con la distancia)
  df["SCORE_CERCANIA"] = np.exp(-dist / escala_dist_km).fillna(0.0)
  # Mayor PGA -> mayor demanda sismica
  df["SCORE_PGA"] = 1.0 - np.exp(-pga_vals.fillna(0.0) / escala_pga)
  # Menor Vs30 -> suelo mas blando / mayor amplificacion
  df["SCORE_VS30"] = np.clip(
      (760.0 - vs30.fillna(760.0)) / (760.0 - 150.0), 0.0, 1.0
>>>>>>> refs/remotes/origin/main
  )

  df["RISK_SCORE"] = 100.0 * (
      w_pga * df["SCORE_PGA"]
      + w_vs30 * df["SCORE_VS30"]
      + w_dist * df["SCORE_CERCANIA"]
  )
  return df.sort_values("RISK_SCORE", ascending=False).reset_index(drop=True)


<<<<<<< HEAD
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
=======
# Input  : impacto_path (Path), pga_en_cm_s2 (bool)
# Output : Path | None -> ruta del risk_score generado
# Calcula el risk score para un archivo de impacto y lo guarda en su carpeta
def procesar_evento(
    impacto_path: Path, pga_en_cm_s2: bool = False
) -> Path | None:
  carpeta_evento = impacto_path.parent
  nombre_limpio = impacto_path.stem.replace("impacto_consolidado_", "")

  df_imp = leer_csv_seguro(impacto_path)
  if df_imp.empty:
    print(
        f"[AVISO] {impacto_path.name} esta vacio o no se puede leer; se omite"
    )
    return None

  col_lat, col_lon = _detectar_coordenadas(df_imp)
  epi_lat, epi_lon = leer_coordenadas_evento(carpeta_evento)
  tiene_epicentro = pd.notna(epi_lat) and pd.notna(epi_lon)

  if not col_lat or not col_lon:
    if not tiene_epicentro:
      print(
          f"[AVISO] {impacto_path.name} no tiene coordenadas ni epicentro;"
          " se omite"
      )
      return None
    df_imp["latitude"] = float(epi_lat)
    df_imp["longitude"] = float(epi_lon)
    col_lat, col_lon = "latitude", "longitude"
  else:
    lat = pd.to_numeric(df_imp[col_lat], errors="coerce")
    lon = pd.to_numeric(df_imp[col_lon], errors="coerce")
    valido = (
        lat.between(-90, 90)
        & lon.between(-180, 180)
    )

    if tiene_epicentro:
      # Rellena las localidades sin coordenadas con el epicentro
      lat = lat.where(valido, float(epi_lat))
      lon = lon.where(valido, float(epi_lon))
    elif not valido.any():
      print(
          f"[AVISO] {impacto_path.name} no tiene coordenadas validas; se omite"
      )
      return None

    df_imp[col_lat] = lat
    df_imp[col_lon] = lon

  stations_path = resolver_estaciones_evento(carpeta_evento)
  if stations_path is None:
    print(
        f"[AVISO] Sin archivo de estaciones valido en {carpeta_evento};"
        f" se omite {impacto_path.name}"
>>>>>>> refs/remotes/origin/main
    )
    return None

  df_st = preparar_estaciones(stations_path)
  if df_st.empty:
    print(
<<<<<<< HEAD
        f"[AVISO] Sin estaciones válidas en {stations_path}; se omite"
=======
        f"[AVISO] Sin estaciones validas en {stations_path}; se omite"
>>>>>>> refs/remotes/origin/main
        f" {impacto_path.name}"
    )
    return None

  df_asoc = asociar_estacion_mas_cercana(df_imp, df_st)
  df_scored = calcular_risk_score(df_asoc, pga_en_cm_s2=pga_en_cm_s2)

<<<<<<< HEAD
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
=======
  salida_csv = carpeta_evento / f"risk_score_{nombre_limpio}.csv"
  try:
    df_scored.to_csv(salida_csv, index=False)
  except OSError as exc:
    print(f"[AVISO] No se pudo escribir {salida_csv}: {exc}")
    return None

  print(
      f"[OK] {salida_csv}  "
      f"(estaciones: {stations_path.name}, filas: {len(df_scored)})"
  )
  return salida_csv


# Input  : base_dir (Path | None)
# Output : list[Path] -> archivos risk_score generados
# Recorre todos los eventos y genera su tabla de riesgo sin abortar por errores
def generar_todos(base_dir=None) -> list[Path]:
  archivos_impacto = buscar_archivos_impacto(base_dir)

  if not archivos_impacto:
    raiz = resolver_raiz_datos(base_dir)
    print(
        "[AVISO] No se encontraron archivos 'impacto_consolidado_*.csv' en"
        f" {raiz}"
    )
    return []

  generados: list[Path] = []
  for imp_path in archivos_impacto:
    try:
      resultado = procesar_evento(imp_path)
      if resultado is not None:
        generados.append(resultado)
    except Exception as exc:
      print(f"[ERROR] Fallo {imp_path}: {exc}")

  print(f"\nTotal de tablas de riesgo generadas: {len(generados)}")
  return generados


if __name__ == "__main__":
  generar_todos()
>>>>>>> refs/remotes/origin/main
