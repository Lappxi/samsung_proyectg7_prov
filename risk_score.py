from pathlib import Path
import numpy as np
import pandas as pd


def buscar_archivos_impacto(base_dir: Path) -> list[Path]:
  # Busca archivos CSV de impacto en subcarpetas
  raiz_datos = base_dir / "datos_extraidos"
  if not raiz_datos.exists():
    raiz_datos = base_dir
  return sorted(raiz_datos.rglob("impacto_consolidado_*.csv"))


def buscar_impacto_evento(carpeta_evento: Path) -> Path | None:
  """Retorna el primer impacto_consolidado_*.csv dentro de la carpeta del evento."""
  archivos = sorted(Path(carpeta_evento).glob("impacto_consolidado_*.csv"))
  return archivos[0] if archivos else None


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


def leer_coordenadas_epicentro(carpeta_evento: Path) -> tuple[float, float]:
  """Lee las coordenadas del epicentro desde earthquake_information.csv."""
  ruta_info = carpeta_evento / "earthquake_information.csv"
  if not ruta_info.is_file():
    raise FileNotFoundError(
        f"No se encontró earthquake_information.csv en {carpeta_evento}"
    )

  info = pd.read_csv(ruta_info)
  if not {"FIELD", "DESCRIPTION"}.issubset(info.columns):
    raise ValueError(
        f"Formato inesperado en {ruta_info}; se requieren FIELD y DESCRIPTION."
    )

  campos = info.set_index("FIELD")["DESCRIPTION"]
  try:
    latitud = float(campos["Latitude (decimal degrees)"])
    longitud = float(campos["Longitude (decimal degrees)"])
  except (KeyError, TypeError, ValueError) as error:
    raise ValueError(
        f"No se pudieron leer las coordenadas del epicentro en {ruta_info}."
    ) from error

  if (
      not np.isfinite(latitud)
      or not np.isfinite(longitud)
      or not -90 <= latitud <= 90
      or not -180 <= longitud <= 180
  ):
    raise ValueError(f"Coordenadas de epicentro inválidas en {ruta_info}.")
  return latitud, longitud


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


def preparar_gmf(gmf_paths: list[Path]) -> pd.DataFrame:
  """Combina los valores GMPE de todos los GMF usando la mediana por sitio."""
  mediciones = []
  for ruta in gmf_paths:
    gmf = pd.read_csv(ruta, comment="#")
    col_lat = _detectar_columna(gmf, ["latitude", "lat"])
    col_lon = _detectar_columna(gmf, ["longitude", "lon", "lng"])
    col_id = _detectar_columna(gmf, ["custom_site_id", "site_id", "id"])
    if not col_lat or not col_lon:
      raise ValueError(
          f"No se encontraron coordenadas en {ruta}. "
          f"Columnas disponibles: {list(gmf.columns)}"
      )

    columnas_modelo = [
        columna
        for columna in gmf.columns
        if columna not in {col_lat, col_lon, col_id}
    ]
    valores = gmf[columnas_modelo].apply(pd.to_numeric, errors="coerce")
    valores = valores.dropna(axis=1, how="all")
    if valores.shape[1] == 0:
      raise ValueError(f"No hay valores PGA de modelos GMPE en {ruta}.")

    cantidad_modelos = valores.shape[1]
    bloque = pd.DataFrame({
        "SITE_LAT": np.repeat(
            pd.to_numeric(gmf[col_lat], errors="coerce").to_numpy(),
            cantidad_modelos,
        ),
        "SITE_LON": np.repeat(
            pd.to_numeric(gmf[col_lon], errors="coerce").to_numpy(),
            cantidad_modelos,
        ),
        "PGA_GMF": valores.to_numpy(dtype=float).reshape(-1),
    })
    bloque = bloque.replace([np.inf, -np.inf], np.nan).dropna()
    if not bloque.empty:
      mediciones.append(bloque)

  if not mediciones:
    raise ValueError("Los archivos GMF no contienen coordenadas y PGA válidos.")

  todas = pd.concat(mediciones, ignore_index=True)
  todas["SITE_LAT"] = todas["SITE_LAT"].round(6)
  todas["SITE_LON"] = todas["SITE_LON"].round(6)
  return (
      todas.groupby(["SITE_LAT", "SITE_LON"], as_index=False)["PGA_GMF"]
      .median()
  )


def preparar_site_model(site_model_path: Path) -> pd.DataFrame:
  """Normaliza coordenadas y Vs30 de site_model.csv."""
  site_model = pd.read_csv(site_model_path)
  col_lat = _detectar_columna(site_model, ["latitude", "lat"])
  col_lon = _detectar_columna(site_model, ["longitude", "lon", "lng"])
  col_vs30 = _detectar_columna(
      site_model, ["vs30", "vs30_ms", "vs_30", "site_vs30"]
  )
  if not col_lat or not col_lon or not col_vs30:
    raise ValueError(
        f"No se encontraron latitud, longitud y Vs30 en {site_model_path}. "
        f"Columnas disponibles: {list(site_model.columns)}"
    )

  sitios = pd.DataFrame({
      "SITE_LAT": pd.to_numeric(site_model[col_lat], errors="coerce"),
      "SITE_LON": pd.to_numeric(site_model[col_lon], errors="coerce"),
      "VS30_SITE_MODEL": pd.to_numeric(
          site_model[col_vs30], errors="coerce"
      ),
  })
  return sitios.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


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


def asociar_valor_mas_cercano(
    df_localidades: pd.DataFrame,
    sitios: pd.DataFrame,
    col_valor_sitio: str,
    col_salida: str,
    col_distancia: str,
) -> pd.DataFrame:
  """Asocia a cada localidad el valor del sitio geográfico más cercano."""
  df = df_localidades.copy()
  col_lat = _detectar_columna(df, ["latitude", "lat"])
  col_lon = _detectar_columna(df, ["longitude", "lon", "lng"])
  if not col_lat or not col_lon:
    raise ValueError(
        "El DataFrame de localidades debe tener coordenadas latitude/longitude."
    )
  if sitios.empty:
    raise ValueError(f"No hay sitios válidos para asociar {col_salida}.")

  lat_local = pd.to_numeric(df[col_lat], errors="coerce").to_numpy()
  lon_local = pd.to_numeric(df[col_lon], errors="coerce").to_numpy()
  lat_sitio = sitios["SITE_LAT"].to_numpy()
  lon_sitio = sitios["SITE_LON"].to_numpy()
  valores = np.full(len(df), np.nan)
  distancias = np.full(len(df), np.nan)
  datos_sitio = sitios[col_valor_sitio].to_numpy()

  for inicio in range(0, len(df), 256):
    fin = min(inicio + 256, len(df))
    distancia = haversine_km(
        lat_local[inicio:fin, None],
        lon_local[inicio:fin, None],
        lat_sitio[None, :],
        lon_sitio[None, :],
    )
    for indice in range(inicio, fin):
      if np.isnan(lat_local[indice]) or np.isnan(lon_local[indice]):
        continue
      fila_distancia = distancia[indice - inicio]
      indice_cercano = int(np.argmin(fila_distancia))
      valores[indice] = datos_sitio[indice_cercano]
      distancias[indice] = fila_distancia[indice_cercano]

  df[col_salida] = valores
  df[col_distancia] = distancias
  return df


def calcular_risk_score(
    df_asociado: pd.DataFrame,
    pesos: tuple[float, float, float] = (0.30, 0.45, 0.25),
    escala_pga: float = 0.50,
    k_tasa_colapso: float = 100.0,
    pga_en_cm_s2: bool = False,
) -> pd.DataFrame:
  """Calcula el score con pesos colapso/PGA/Vs30 y suaviza tasas pequeñas."""
  w_colapso, w_pga, w_vs30 = pesos
  if not np.isfinite(k_tasa_colapso) or k_tasa_colapso < 0:
    raise ValueError("k_tasa_colapso debe ser un número finito no negativo.")

  df = df_asociado.copy()
  df = df.drop(columns=["SCORE_CERCANIA"], errors="ignore")
  columnas_tasa = {
      "TAXONOMIA",
      "COLLAPSE",
      "SAFE_BASE",
      "MINOR",
      "MODERATE",
      "SEVERE",
  }
  faltantes = columnas_tasa.difference(df.columns)
  if faltantes:
    raise ValueError(
        "Faltan columnas para calcular la tasa de colapsos por taxonomía: "
        f"{', '.join(sorted(faltantes))}"
    )
  faltantes_mediciones = {"PGA_USADO", "VS30_USADO"}.difference(df.columns)
  if faltantes_mediciones:
    raise ValueError(
        "Faltan las mediciones requeridas para el score: "
        f"{', '.join(sorted(faltantes_mediciones))}"
    )

  conteos = df[
      ["SAFE_BASE", "MINOR", "MODERATE", "SEVERE", "COLLAPSE"]
  ].apply(pd.to_numeric, errors="coerce")
  total_conocido = conteos.sum(axis=1, min_count=1)
  taxonomia = df["TAXONOMIA"].astype("string").str.strip().replace("", pd.NA)
  tasas = pd.DataFrame({
      "taxonomia": taxonomia,
      "colapsos": conteos["COLLAPSE"],
      "total_conocido": total_conocido,
  })
  validas = tasas["colapsos"].notna() & tasas["total_conocido"].gt(0)
  tasas_validas = tasas.loc[validas]
  if not tasas_validas.empty:
    tasa_global = (
        tasas_validas["colapsos"].sum()
        / tasas_validas["total_conocido"].sum()
    )
    tasas_por_taxonomia = (
        tasas_validas.loc[tasas_validas["taxonomia"].notna()]
        .groupby("taxonomia")[["colapsos", "total_conocido"]]
        .sum()
    )
    tasas_por_taxonomia["tasa_observada"] = (
        tasas_por_taxonomia["colapsos"]
        / tasas_por_taxonomia["total_conocido"]
    )
    tasas_por_taxonomia["tasa_ajustada"] = (
        tasas_por_taxonomia["colapsos"] + tasa_global * k_tasa_colapso
    ) / (tasas_por_taxonomia["total_conocido"] + k_tasa_colapso)

    df["TASA_COLAPSO_GLOBAL"] = tasa_global
    df["COLAPSOS_TAXONOMIA"] = taxonomia.map(
        tasas_por_taxonomia["colapsos"]
    )
    df["TOTAL_EVALUADO_TAXONOMIA"] = taxonomia.map(
        tasas_por_taxonomia["total_conocido"]
    )
    df["TASA_COLAPSO_OBSERVADA_POR_TAXONOMIA"] = taxonomia.map(
        tasas_por_taxonomia["tasa_observada"]
    )
    df["TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA"] = taxonomia.map(
        tasas_por_taxonomia["tasa_ajustada"]
    )
  else:
    df["TASA_COLAPSO_GLOBAL"] = np.nan
    df["COLAPSOS_TAXONOMIA"] = np.nan
    df["TOTAL_EVALUADO_TAXONOMIA"] = np.nan
    df["TASA_COLAPSO_OBSERVADA_POR_TAXONOMIA"] = np.nan
    df["TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA"] = np.nan

  pga_vals = pd.to_numeric(df["PGA_USADO"], errors="coerce")
  if pga_en_cm_s2:
    pga_vals = pga_vals / 980.665

  # Mayor PGA -> mayor demanda sísmica
  df["SCORE_PGA"] = 1.0 - np.exp(-pga_vals.fillna(0.0) / escala_pga)
  # Menor Vs30 -> suelo más blando / mayor amplificación
  df["SCORE_VS30"] = np.clip(
      (760.0 - pd.to_numeric(df["VS30_USADO"], errors="coerce").fillna(760.0))
      / (760.0 - 150.0),
      0.0,
      1.0,
  )

  df["RISK_SCORE"] = 100.0 * (
      w_pga * df["SCORE_PGA"]
      + w_vs30 * df["SCORE_VS30"]
      + w_colapso * df["TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA"].fillna(0.0)
  ) / (
      w_pga
      + w_vs30
      + w_colapso
      * df["TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA"].notna().astype(float)
  )
  return df.sort_values("RISK_SCORE", ascending=False).reset_index(drop=True)


def procesar_evento(
    impacto_path: Path, pga_en_cm_s2: bool = False
) -> Path | None:
  """Calcula el score con GMF/site_model y usa estaciones si falta una fuente."""
  carpeta_evento = impacto_path.parent
  df_imp = pd.read_csv(impacto_path)
  col_lat = _detectar_columna(df_imp, ["latitude", "lat"])
  col_lon = _detectar_columna(df_imp, ["longitude", "lon", "lng"])
  if not col_lat or not col_lon:
    print(
        f"[AVISO] {impacto_path.name} no tiene columnas de latitud/longitud;"
        " se omite"
    )
    return None
  if df_imp.empty:
    print(f"[AVISO] {impacto_path.name} no contiene registros; se omite")
    return None

  carpeta_gmf = carpeta_evento / "4_OpenQuake_gmfs"
  archivos_gmf = sorted(
      (carpeta_gmf / "Sensitivity").glob("gmf_median_PGA*.csv")
  )
  ruta_site_model = carpeta_gmf / "site_model.csv"
  tiene_site_model = ruta_site_model.is_file()
  necesita_respaldo = not archivos_gmf or not tiene_site_model

  df_asoc = df_imp.copy()
  stations_path = None
  if necesita_respaldo:
    stations_path = resolver_estaciones_evento(carpeta_evento)
    if stations_path is None:
      faltantes = []
      if not archivos_gmf:
        faltantes.append("gmf_median_PGA*.csv")
      if not tiene_site_model:
        faltantes.append("site_model.csv")
      print(
          f"[AVISO] Faltan {', '.join(faltantes)} y no hay estación de "
          f"respaldo en {carpeta_evento}; se omite {impacto_path.name}"
      )
      return None

    df_st = preparar_estaciones(stations_path)
    if df_st.empty:
      print(
          f"[AVISO] Sin estaciones válidas en {stations_path}; se omite"
          f" {impacto_path.name}"
      )
      return None
    df_asoc = asociar_estacion_mas_cercana(df_asoc, df_st)

  if archivos_gmf:
    sitios_gmf = preparar_gmf(archivos_gmf)
    df_asoc = asociar_valor_mas_cercano(
        df_asoc,
        sitios_gmf,
        "PGA_GMF",
        "PGA_USADO",
        "DIST_GMF_KM",
    )
    df_asoc["FUENTE_PGA"] = (
        f"gmf_median_PGA (mediana de {len(archivos_gmf)} archivos)"
    )
  else:
    df_asoc["PGA_USADO"] = df_asoc["PGA_ESTACION"]
    df_asoc["FUENTE_PGA"] = f"Estaciones ({stations_path.name})"

  if tiene_site_model:
    sitios_vs30 = preparar_site_model(ruta_site_model)
    df_asoc = asociar_valor_mas_cercano(
        df_asoc,
        sitios_vs30,
        "VS30_SITE_MODEL",
        "VS30_USADO",
        "DIST_SITE_MODEL_KM",
    )
    df_asoc["FUENTE_VS30"] = "site_model.csv"
  else:
    df_asoc["VS30_USADO"] = df_asoc["VS30_ESTACION"]
    df_asoc["FUENTE_VS30"] = f"Estaciones ({stations_path.name})"

  latitud_epicentro, longitud_epicentro = leer_coordenadas_epicentro(
      carpeta_evento
  )
  df_asoc["DIST_EPICENTRO_KM"] = haversine_km(
      pd.to_numeric(df_asoc[col_lat], errors="coerce").to_numpy(),
      pd.to_numeric(df_asoc[col_lon], errors="coerce").to_numpy(),
      latitud_epicentro,
      longitud_epicentro,
  )
  df_scored = calcular_risk_score(df_asoc, pga_en_cm_s2=pga_en_cm_s2)

  nombre_limpio = impacto_path.stem.replace("impacto_consolidado_", "")
  salida_csv = carpeta_evento / f"risk_score_{nombre_limpio}.csv"
  df_scored.to_csv(salida_csv, index=False)
  print(
      f"[OK] {salida_csv}  (PGA: {df_scored['FUENTE_PGA'].iloc[0]}; "
      f"Vs30: {df_scored['FUENTE_VS30'].iloc[0]})"
  )
  return salida_csv


def generar_todos(
    base_dir: Path | str | None = None,
    pga_en_cm_s2: bool = False,
) -> list[Path]:
  """Genera risk_score_*.csv para todos los eventos con impacto consolidado."""
  raiz = (
      Path(base_dir)
      if base_dir is not None
      else Path(__file__).resolve().parent
  )
  archivos_impacto = buscar_archivos_impacto(raiz)

  if not archivos_impacto:
    print(
        "[AVISO] No se encontraron archivos 'impacto_consolidado_*.csv' en "
        f"{raiz}"
    )
    return []

  generados = []
  for imp_path in archivos_impacto:
    try:
      res = procesar_evento(imp_path, pga_en_cm_s2=pga_en_cm_s2)
      if res is not None:
        generados.append(res)
    except Exception as exc:
      print(f"[ERROR] Falló {imp_path}: {exc}")

  print(f"\nTotal de tablas de riesgo generadas: {len(generados)}")
  return generados


if __name__ == "__main__":
  generar_todos()