#!/usr/bin/env python3
"""Simulación terminal de asignación de grupos de atención temprana."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parent
RISK_DEFAULT = RAIZ / "datos_extraidos/Japan/Kobe/risk_score_Kobe.csv"
STATIONS_DEFAULT = RAIZ / "datos_extraidos/Japan/Kobe/3_Recording_Stations/Stations_USGS.csv"


def haversine_km(lat1, lon1, lat2, lon2):
    radio = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radio * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def normalizar(series):
    valores = pd.to_numeric(series, errors="coerce").fillna(0.0)
    minimo = valores.min()
    rango = valores.max() - minimo
    if rango == 0:
        return pd.Series(np.zeros(len(valores)), index=valores.index)
    return (valores - minimo) / rango


def peso_taxonomia(taxonomia):
    texto = str(taxonomia).lower()
    if "unknown" in texto:
        return 0.50
    if "masonry" in texto or "timber" in texto:
        return 1.00
    if "wood" in texto:
        return 0.90
    if "precast" in texto:
        return 0.85
    if "combined" in texto:
        return 0.75
    if "steel" in texto:
        return 0.70
    if "reinforced concrete" in texto or "cr/" in texto:
        return 0.65
    return 0.60


def preparar_datos(ruta_risk, ruta_stations):
    df = pd.read_csv(ruta_risk)
    estaciones = pd.read_csv(ruta_stations)

    columnas = {"UBICACION_ZONA", "TAXONOMIA", "COLLAPSE", "RISK_SCORE", "latitude", "longitude"}
    faltantes = columnas - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en risk_score: {sorted(faltantes)}")

    lat_col = "LATITUDE" if "LATITUDE" in estaciones.columns else "latitude"
    lon_col = "LONGITUDE" if "LONGITUDE" in estaciones.columns else "longitude"
    if lat_col not in estaciones.columns or lon_col not in estaciones.columns:
        raise ValueError("Stations_USGS.csv no contiene LATITUDE/LONGITUDE")

    df = df.copy()
    df["COLLAPSE"] = pd.to_numeric(df["COLLAPSE"], errors="coerce").fillna(0.0)
    df["RISK_SCORE"] = pd.to_numeric(df["RISK_SCORE"], errors="coerce").fillna(0.0)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    zonas = (
        df.groupby("UBICACION_ZONA", as_index=False)
        .agg(
            COLAPSOS=("COLLAPSE", "sum"),
            RISK_PROMEDIO=("RISK_SCORE", "mean"),
            RISK_MAXIMO=("RISK_SCORE", "max"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            TIPOS_ESTRUCTURA=("TAXONOMIA", "nunique"),
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["UBICACION_ZONA", "latitude", "longitude"])
        .reset_index(drop=True)
    )

    est_lat = pd.to_numeric(estaciones[lat_col], errors="coerce").to_numpy()
    est_lon = pd.to_numeric(estaciones[lon_col], errors="coerce").to_numpy()
    est_names = estaciones.get(
        "STATION_NAME",
        estaciones.get("STATION_ID", pd.Series(estaciones.index.astype(str))),
    ).astype(str).to_numpy()

    indices_validos = np.isfinite(est_lat) & np.isfinite(est_lon)
    est_lat = est_lat[indices_validos]
    est_lon = est_lon[indices_validos]
    est_names = est_names[indices_validos]

    if len(est_lat) == 0:
        raise ValueError("No hay estaciones USGS con coordenadas válidas")

    estaciones_cercanas = []
    distancias = []
    for fila in zonas.itertuples(index=False):
        distancia = haversine_km(fila.latitude, fila.longitude, est_lat, est_lon)
        indice = int(np.argmin(distancia))
        estaciones_cercanas.append(est_names[indice])
        distancias.append(float(distancia[indice]))

    zonas["ESTACION_CERCANA"] = estaciones_cercanas
    zonas["DISTANCIA_ESTACION_KM"] = distancias

    pesos = df.groupby("UBICACION_ZONA")["TAXONOMIA"].apply(
        lambda taxonomias: max(peso_taxonomia(t) for t in taxonomias)
    )
    zonas["PESO_TAXONOMIA"] = zonas["UBICACION_ZONA"].map(pesos).fillna(0.0)

    zonas["NORM_RISK"] = normalizar(zonas["RISK_MAXIMO"])
    zonas["NORM_COLAPSOS"] = normalizar(zonas["COLAPSOS"])
    zonas["SCORE_PONDERADO"] = (
        55.0 * zonas["NORM_RISK"]
        + 30.0 * zonas["NORM_COLAPSOS"]
        + 15.0 * zonas["PESO_TAXONOMIA"]
    )
    return zonas


def asignar_greedy(zonas, grupos):
    resultado = zonas.sort_values(
        ["RISK_MAXIMO", "COLAPSOS"], ascending=[False, False]
    ).head(grupos).copy()
    resultado["ORDEN"] = range(1, len(resultado) + 1)
    resultado["GRUPOS_ASIGNADOS"] = 1
    resultado["ESTRATEGIA"] = "GREEDY_RISK"
    return resultado


def asignar_ponderada(zonas, grupos):
    resultado = zonas.sort_values(
        ["SCORE_PONDERADO", "COLAPSOS"], ascending=[False, False]
    ).head(grupos).copy()
    resultado["ORDEN"] = range(1, len(resultado) + 1)
    resultado["GRUPOS_ASIGNADOS"] = 1
    resultado["ESTRATEGIA"] = "PONDERADA"
    return resultado


def imprimir_resultado(nombre, resultado):
    print(f"\n=== {nombre} ===")
    if resultado.empty:
        print("No se asignaron zonas.")
        return
    for fila in resultado.itertuples(index=False):
        print(
            f"{fila.ORDEN:2d}. {fila.UBICACION_ZONA:<55} "
            f"grupos=1 | riesgo={fila.RISK_MAXIMO:.2f} "
            f"| colapsos={fila.COLAPSOS:.0f} "
            f"| estación={fila.ESTACION_CERCANA}"
        )


def nombre_evento(ruta_risk):
    nombre = ruta_risk.stem.replace("risk_score_", "")
    return nombre


def localizar_estaciones(ruta_risk):
    carpeta_evento = ruta_risk.parent
    candidatos = [
        carpeta_evento / "3_Recording_Stations" / "Stations_USGS.csv",
        carpeta_evento / "Stations_USGS.csv",
    ]
    for candidato in candidatos:
        if candidato.is_file():
            return candidato
    return None


def main():
    parser = argparse.ArgumentParser(description="Simula asignación de grupos de atención temprana")
    parser.add_argument("--grupos", type=int, default=10, help="Cantidad de grupos disponibles")
    parser.add_argument("--todos", action="store_true", help="Procesa todos los archivos risk_score_*.csv")
    parser.add_argument("--risk", type=Path, default=RISK_DEFAULT, help="Ruta a un risk_score_*.csv")
    parser.add_argument("--stations", type=Path, help="Ruta opcional a Stations_USGS.csv")
    parser.add_argument("--salida", type=Path, default=RAIZ / "resultado_asignacion_kobe.csv")
    args = parser.parse_args()

    if args.grupos < 1:
        parser.error("--grupos debe ser mayor que cero")

    if args.todos:
        archivos_risk = sorted((RAIZ / "datos_extraidos").rglob("risk_score_*.csv"))
        if not archivos_risk:
            parser.error("No se encontraron archivos risk_score_*.csv")
        args.salida = RAIZ / "resultado_asignacion_todos_eventos.csv"
    else:
        archivos_risk = [args.risk]

    resultados = []
    eventos = []

    print("SIMULACIÓN DE ASIGNACIÓN DE GRUPOS")
    print(f"Eventos procesados: {len(archivos_risk)}")
    print(f"Grupos por evento: {args.grupos}")

    for ruta_risk in archivos_risk:
        try:
            ruta_estaciones = args.stations if args.stations else localizar_estaciones(ruta_risk)
            if ruta_estaciones is None:
                print(f"\n[OMITIDO] {nombre_evento(ruta_risk)}: falta Stations_USGS.csv")
                continue

            zonas = preparar_datos(ruta_risk, ruta_estaciones)
            greedy = asignar_greedy(zonas, args.grupos)
            ponderada = asignar_ponderada(zonas, args.grupos)
            evento = nombre_evento(ruta_risk)

            greedy["EVENTO"] = evento
            ponderada["EVENTO"] = evento
            resultados.extend([greedy, ponderada])

            coincidencias = set(greedy["UBICACION_ZONA"]) & set(ponderada["UBICACION_ZONA"])
            eventos.append({
                "EVENTO": evento,
                "ZONAS_ANALIZADAS": len(zonas),
                "GRUPOS": args.grupos,
                "ZONAS_COINCIDENTES": len(coincidencias),
            })

            if not args.todos:
                print(f"\nEvento: {evento}")
                print(f"Zonas analizadas: {len(zonas)}")
                print("Criterio Greedy: RISK_MAXIMO descendente y COLAPSOS como desempate")
                print("Criterio ponderado: 55% riesgo + 30% colapsos + 15% peso de taxonomía")
                imprimir_resultado("GREEDY", greedy)
                imprimir_resultado("PONDERADA", ponderada)
                print(f"Zonas coincidentes: {len(coincidencias)}")
        except Exception as error:
            print(f"\n[OMITIDO] {nombre_evento(ruta_risk)}: {error}")

    if not resultados:
        parser.error("Ningún evento pudo procesarse")

    columnas_salida = [
        "EVENTO", "ESTRATEGIA", "ORDEN", "UBICACION_ZONA", "RISK_MAXIMO",
        "RISK_PROMEDIO", "COLAPSOS", "TIPOS_ESTRUCTURA", "PESO_TAXONOMIA",
        "SCORE_PONDERADO", "ESTACION_CERCANA", "DISTANCIA_ESTACION_KM",
        "GRUPOS_ASIGNADOS",
    ]
    comparacion = pd.concat(resultados, ignore_index=True)[columnas_salida]
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    comparacion.to_csv(args.salida, index=False)

    print(f"\nResultado exportado: {args.salida}")
    if args.todos:
        resumen = pd.DataFrame(eventos)
        ruta_resumen = RAIZ / "resumen_asignacion_todos_eventos.csv"
        resumen.to_csv(ruta_resumen, index=False)
        print(f"Resumen por evento: {ruta_resumen}")
        print(resumen.to_string(index=False))


if __name__ == "__main__":
    main()
