#!/usr/bin/env python3
"""Análisis global de fragilidad sísmica usando los CSV risk_score_*.csv."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parent
BASE_DATOS = RAIZ / "datos_extraidos"


def cargar_eventos():
    archivos = sorted(BASE_DATOS.rglob("risk_score_*.csv"))
    marcos = []
    for ruta in archivos:
        try:
            df = pd.read_csv(ruta)
            df["ARCHIVO_RISK"] = ruta.name
            marcos.append(df)
        except Exception as error:
            print(f"[OMITIDO] {ruta}: {error}")
    if not marcos:
        raise RuntimeError("No se encontraron archivos risk_score_*.csv")

    df = pd.concat(marcos, ignore_index=True, sort=False)
    columnas_numericas = [
        "PGA_USADO", "RISK_SCORE", "COLLAPSE", "SEVERE", "MODERATE",
        "MINOR", "SAFE_BASE", "UNKNOWN", "COLAPSOS_TAXONOMIA",
        "TOTAL_EVALUADO_TAXONOMIA", "TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA",
        "TASA_COLAPSO_OBSERVADA_POR_TAXONOMIA", "VS30_USADO",
        "DIST_EPICENTRO_KM", "latitude", "longitude",
    ]
    for columna in columnas_numericas:
        if columna in df.columns:
            df[columna] = pd.to_numeric(df[columna], errors="coerce")
    return df


def limpiar_datos(df):
    columnas_requeridas = {
        "EVENTO", "UBICACION_ZONA", "TAXONOMIA", "COLLAPSE",
        "PGA_USADO", "RISK_SCORE",
    }
    faltantes = columnas_requeridas - set(df.columns)
    if faltantes:
        raise RuntimeError(f"Faltan columnas necesarias: {sorted(faltantes)}")

    df = df.copy()
    df["TAXONOMIA"] = df["TAXONOMIA"].fillna("Desconocida").astype(str).str.strip()
    df["TAXONOMIA"] = df["TAXONOMIA"].replace("", "Desconocida")
    df["EVENTO"] = df["EVENTO"].fillna("Evento desconocido").astype(str)
    df["UBICACION_ZONA"] = df["UBICACION_ZONA"].fillna("Zona desconocida").astype(str)

    for columna in ["COLLAPSE", "PGA_USADO", "RISK_SCORE"]:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")

    antes = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["TAXONOMIA", "COLLAPSE", "PGA_USADO", "RISK_SCORE"])
    df = df[df["COLLAPSE"] >= 0]
    eliminados = antes - len(df)
    print(f"Filas cargadas: {antes}")
    print(f"Filas válidas para el análisis: {len(df)}")
    print(f"Filas eliminadas por datos faltantes o inválidos: {eliminados}")
    return df


def analizar_tipologias(df, salida):
    resumen = df.groupby("TAXONOMIA", as_index=False).agg(
        REGISTROS=("TAXONOMIA", "size"),
        EVENTOS=("EVENTO", "nunique"),
        COLAPSOS_PROMEDIO=("COLLAPSE", "mean"),
        COLAPSOS_TOTAL=("COLLAPSE", "sum"),
        PGA_PROMEDIO=("PGA_USADO", "mean"),
        RISK_PROMEDIO=("RISK_SCORE", "mean"),
    )
    if "TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA" in df.columns:
        observada = df.groupby("TAXONOMIA", as_index=False)["TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA"].mean()
        observada.columns = ["TAXONOMIA", "TASA_COLAPSO_AJUSTADA"]
        resumen = resumen.merge(observada, on="TAXONOMIA", how="left")
    resumen = resumen.sort_values(
        ["COLAPSOS_PROMEDIO", "RISK_PROMEDIO"], ascending=False
    ).reset_index(drop=True)
    resumen.to_csv(salida / "fragilidad_por_tipologia.csv", index=False)

    top = resumen.head(15)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(top["TAXONOMIA"].astype(str)[::-1], top["COLAPSOS_PROMEDIO"][::-1])
    ax.set_xlabel("Número promedio de colapsos por registro")
    ax.set_ylabel("Taxonomía estructural")
    ax.set_title("Tipologías estructurales con mayor fragilidad observada")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(salida / "fragilidad_por_tipologia.png", dpi=150)
    plt.close(fig)
    return resumen


def analizar_pga(df, salida):
    df_pga = df[df["PGA_USADO"] >= 0].copy()
    df_pga["RANGO_PGA"] = pd.cut(
        df_pga["PGA_USADO"],
        bins=[-0.001, 0.1, 0.3, 0.5, 0.7, 1.0, np.inf],
        labels=["<0.1 g", "0.1–0.3 g", "0.3–0.5 g", "0.5–0.7 g", "0.7–1.0 g", ">1.0 g"],
    )

    resumen = df_pga.groupby("RANGO_PGA", observed=True).agg(
        REGISTROS=("COLLAPSE", "size"),
        COLAPSOS_PROMEDIO=("COLLAPSE", "mean"),
        COLAPSOS_TOTAL=("COLLAPSE", "sum"),
        PGA_PROMEDIO=("PGA_USADO", "mean"),
        RISK_PROMEDIO=("RISK_SCORE", "mean"),
    ).reset_index()
    resumen.to_csv(salida / "fragilidad_por_rango_pga.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(resumen["RANGO_PGA"].astype(str), resumen["COLAPSOS_PROMEDIO"], marker="o")
    ax.set_xlabel("Rango de PGA")
    ax.set_ylabel("Colapsos promedio")
    ax.set_title("Daño por intensidad sísmica")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(salida / "colapsos_por_pga.png", dpi=150)
    plt.close(fig)

    correlaciones = {}
    for columna in ["PGA_USADO", "RISK_SCORE"]:
        correlaciones[columna] = float(df_pga[[columna, "COLLAPSE"]].corr().iloc[0, 1])
    pd.DataFrame([correlaciones]).to_csv(salida / "correlaciones_intensidad_colapso.csv", index=False)
    return resumen, correlaciones


def analizar_eventos(df, salida):
    resumen = df.groupby("EVENTO", as_index=False).agg(
        REGISTROS=("EVENTO", "size"),
        ZONAS=("UBICACION_ZONA", "nunique"),
        TIPOS_ESTRUCTURA=("TAXONOMIA", "nunique"),
        COLAPSOS_TOTAL=("COLLAPSE", "sum"),
        COLAPSOS_PROMEDIO=("COLLAPSE", "mean"),
        PGA_PROMEDIO=("PGA_USADO", "mean"),
        RISK_PROMEDIO=("RISK_SCORE", "mean"),
    ).sort_values("RISK_PROMEDIO", ascending=False).reset_index(drop=True)
    resumen.to_csv(salida / "comparacion_eventos.csv", index=False)

    top = resumen.head(15)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(top["EVENTO"].astype(str)[::-1], top["RISK_PROMEDIO"][::-1])
    ax.set_xlabel("RISK_SCORE promedio")
    ax.set_ylabel("Evento")
    ax.set_title("Comparación de vulnerabilidad entre eventos")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(salida / "comparacion_eventos.png", dpi=150)
    plt.close(fig)
    return resumen


def generar_mapa_calor(df, salida):
    if not {"PGA_USADO", "COLLAPSE", "TAXONOMIA"}.issubset(df.columns):
        return

    tabla = df.copy()
    tabla["RANGO_PGA"] = pd.cut(
        tabla["PGA_USADO"],
        bins=[-0.001, 0.1, 0.3, 0.5, 0.7, 1.0, np.inf],
        labels=["<0.1", "0.1-0.3", "0.3-0.5", "0.5-0.7", "0.7-1.0", ">1.0"],
    )
    calor = tabla.groupby(["TAXONOMIA", "RANGO_PGA"], observed=True)["COLLAPSE"].mean().unstack("RANGO_PGA")
    top_taxonomias = df.groupby("TAXONOMIA")["COLLAPSE"].mean().nlargest(12).index
    calor = calor.loc[calor.index.intersection(top_taxonomias)]
    calor.to_csv(salida / "mapa_calor_tipologia_pga.csv")

    if calor.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 8))
    imagen = ax.imshow(calor.to_numpy(dtype=float), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(calor.columns)), labels=[str(x) for x in calor.columns])
    ax.set_yticks(range(len(calor.index)), labels=[str(x) for x in calor.index])
    ax.set_xlabel("PGA (g)")
    ax.set_ylabel("Taxonomía")
    ax.set_title("Mapa de calor: colapsos promedio por tipología y PGA")
    fig.colorbar(imagen, ax=ax, label="Colapsos promedio")
    fig.tight_layout()
    fig.savefig(salida / "mapa_calor_tipologia_pga.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Análisis global de fragilidad sísmica")
    parser.add_argument("--salida", type=Path, default=RAIZ / "analisis_fragilidad")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    df = limpiar_datos(cargar_eventos())
    tipologias = analizar_tipologias(df, args.salida)
    por_pga, correlaciones = analizar_pga(df, args.salida)
    eventos = analizar_eventos(df, args.salida)
    generar_mapa_calor(df, args.salida)

    print("\n=== TIPOS MÁS FRÁGILES ===")
    print(tipologias.head(10)[["TAXONOMIA", "REGISTROS", "COLAPSOS_PROMEDIO", "RISK_PROMEDIO"]].to_string(index=False))

    print("\n=== FRAGILIDAD POR PGA ===")
    print(por_pga.to_string(index=False))

    print("\n=== CORRELACIONES ===")
    for columna, valor in correlaciones.items():
        print(f"{columna} vs COLLAPSE: {valor:.4f}")

    print("\n=== EVENTOS MÁS CRÍTICOS ===")
    print(eventos.head(10)[["EVENTO", "ZONAS", "COLAPSOS_TOTAL", "RISK_PROMEDIO"]].to_string(index=False))

    print(f"\nResultados exportados en: {args.salida}")
    print("Nota: el conjunto disponible no incluye una columna consolidada de altura.")
    print("Sa tampoco aparece entre las columnas comunes de todos los archivos.")


if __name__ == "__main__":
    main()
