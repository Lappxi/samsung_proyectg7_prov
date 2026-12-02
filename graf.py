from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from risk_score import (
    asociar_valor_mas_cercano,
    preparar_gmf,
    preparar_site_model,
)

BASE_DIR = Path(__file__).resolve().parent / "datos_extraidos"
MAX_DISTANCIA_GMF_SITE_KM = 5.0

COLUMNAS_REQUERIDAS = {
    "UBICACION_ZONA",
    "TAXONOMIA",
    "RISK_SCORE",
    "TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA",
    "latitude",
    "longitude",
    "VS30_USADO",
    "PGA_USADO",
}


def buscar_archivo_riesgo(nombre_evento: str) -> Path:
    """Encuentra el archivo de riesgo del evento, permitiendo eventos repetidos."""
    consulta = nombre_evento.strip().casefold()
    if not consulta:
        raise ValueError("Escribe el nombre del evento o el archivo de riesgo.")

    archivos = sorted(BASE_DIR.rglob("risk_score_*.csv"))
    coincidencias = [
        ruta
        for ruta in archivos
        if consulta
        in {
            ruta.stem.casefold(),
            ruta.name.casefold(),
            ruta.parent.name.casefold(),
        }
    ]
    if not coincidencias:
        coincidencias = [
            ruta for ruta in archivos if consulta in ruta.stem.casefold()
        ]

    if not coincidencias:
        raise FileNotFoundError(
            f"No se encontró un risk_score para '{nombre_evento}' bajo {BASE_DIR}."
        )
    if len(coincidencias) == 1:
        return coincidencias[0]

    print("Hay varios eventos con ese nombre:")
    for indice, ruta in enumerate(coincidencias, start=1):
        print(f"  {indice}. {ruta.parent.relative_to(BASE_DIR)}")

    seleccion = input("Elige el número del evento: ").strip()
    if not seleccion.isdigit() or not 1 <= int(seleccion) <= len(coincidencias):
        raise ValueError("La selección del evento no es válida.")
    return coincidencias[int(seleccion) - 1]


def buscar_riesgo_en_evento(carpeta_evento: Path | str) -> Path | None:
    """Retorna el primer risk_score_*.csv dentro de la carpeta del evento."""
    archivos = sorted(Path(carpeta_evento).glob("risk_score_*.csv"))
    return archivos[0] if archivos else None


def leer_informacion_evento(ruta: Path) -> dict[str, str]:
    """Lee el CSV del evento en formato FIELD,DESCRIPTION."""
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el archivo del evento: {ruta}")

    info = pd.read_csv(ruta)
    if not {"FIELD", "DESCRIPTION"}.issubset(info.columns):
        raise ValueError(
            f"Formato inesperado en {ruta.name}; se requieren FIELD y DESCRIPTION."
        )
    return dict(zip(info["FIELD"].astype(str), info["DESCRIPTION"].astype(str)))


def distancia_km(
    latitud_a: float,
    longitud_a: float,
    latitud_b: float,
    longitud_b: float,
) -> float:
    radio_tierra_km = 6371.0
    lat1, lat2 = radians(latitud_a), radians(latitud_b)
    diferencia_lat = radians(latitud_b - latitud_a)
    diferencia_lon = radians(longitud_b - longitud_a)
    haversine = (
        sin(diferencia_lat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(diferencia_lon / 2) ** 2
    )
    return 2 * radio_tierra_km * asin(sqrt(min(1.0, haversine)))


def preparar_datos(
    ruta_riesgo: Path, info_evento: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ruta_riesgo)
    if "TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA" not in df.columns:
        if "TASA_DE_COLAPSOS" in df.columns:
            df = df.rename(
                columns={
                    "TASA_DE_COLAPSOS": "TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA"
                }
            )
    faltantes = COLUMNAS_REQUERIDAS.difference(df.columns)
    if faltantes:
        raise ValueError(
            f"Faltan columnas en {ruta_riesgo.name}: {', '.join(sorted(faltantes))}"
        )

    try:
        latitud_epicentro = float(info_evento["Latitude (decimal degrees)"])
        longitud_epicentro = float(info_evento["Longitude (decimal degrees)"])
    except (KeyError, ValueError) as error:
        raise ValueError(
            "No se pudieron leer latitud y longitud del epicentro en "
            "earthquake_information.csv."
        ) from error

    columnas_numericas = [
        "RISK_SCORE",
        "TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA",
        "latitude",
        "longitude",
        "VS30_USADO",
        "PGA_USADO",
    ]
    for columna in columnas_numericas:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")

    df = df.dropna(
        subset=["UBICACION_ZONA", "RISK_SCORE", "latitude", "longitude"]
    )
    if df.empty:
        raise ValueError(f"{ruta_riesgo.name} no contiene datos graficables.")

    resumen = (
        df.groupby("UBICACION_ZONA", as_index=False)
        .agg(
            riesgo_promedio=("RISK_SCORE", "mean"),
            registros=("RISK_SCORE", "count"),
            latitud=("latitude", "mean"),
            longitud=("longitude", "mean"),
            vs30_promedio=("VS30_USADO", "mean"),
            pga_promedio=("PGA_USADO", "mean"),
        )
        .sort_values("riesgo_promedio", ascending=False)
    )
    resumen["distancia_epicentro"] = resumen.apply(
        lambda fila: distancia_km(
            latitud_epicentro,
            longitud_epicentro,
            fila["latitud"],
            fila["longitud"],
        ),
        axis=1,
    )

    filas_taxonomia = df.dropna(subset=["TAXONOMIA", "RISK_SCORE"]).copy()
    filas_taxonomia["TAXONOMIA"] = (
        filas_taxonomia["TAXONOMIA"].astype(str).str.strip()
    )
    filas_taxonomia = filas_taxonomia[filas_taxonomia["TAXONOMIA"] != ""]
    resumen_taxonomia = (
        filas_taxonomia.groupby("TAXONOMIA", as_index=False)
        .agg(
            riesgo_promedio=("RISK_SCORE", "mean"),
            tasa_colapsos=("TASA_COLAPSO_AJUSTADA_POR_TAXONOMIA", "mean"),
            registros=("RISK_SCORE", "count"),
        )
        .sort_values("riesgo_promedio", ascending=False)
    )
    return resumen, resumen_taxonomia


def preparar_comparacion_gmf_site_model(
    ruta_riesgo: Path,
    latitud_epicentro: float,
    longitud_epicentro: float,
) -> pd.DataFrame:
    """Empareja PGA GMF con Vs30 site_model en todos sus puntos cercanos."""
    carpeta_gmf = ruta_riesgo.parent / "4_OpenQuake_gmfs"
    archivos_gmf = sorted(
        (carpeta_gmf / "Sensitivity").glob("gmf_median_PGA*.csv")
    )
    ruta_site_model = carpeta_gmf / "site_model.csv"
    if not archivos_gmf or not ruta_site_model.is_file():
        return pd.DataFrame()

    pga_gmf = preparar_gmf(archivos_gmf)
    site_model = preparar_site_model(ruta_site_model).rename(
        columns={"SITE_LAT": "latitude", "SITE_LON": "longitude"}
    )
    if pga_gmf.empty or site_model.empty:
        return pd.DataFrame()

    pares = asociar_valor_mas_cercano(
        site_model,
        pga_gmf,
        "PGA_GMF",
        "PGA_GMF_ASOCIADO",
        "DIST_GMF_KM",
    )
    pares = pares.loc[
        pares["DIST_GMF_KM"] <= MAX_DISTANCIA_GMF_SITE_KM
    ].copy()
    if pares.empty:
        return pares

    pares["distancia_epicentro"] = [
        distancia_km(
            latitud_epicentro,
            longitud_epicentro,
            latitud,
            longitud,
        )
        for latitud, longitud in zip(pares["latitude"], pares["longitude"])
    ]
    return pares


def graficar_promedio_por_ubicacion(
    ax: plt.Axes, resumen: pd.DataFrame
) -> None:
    ordenado = resumen.sort_values("riesgo_promedio", ascending=True)
    ubicacion_cercana = resumen.loc[
        resumen["distancia_epicentro"].idxmin(), "UBICACION_ZONA"
    ]
    etiquetas_ubicacion = [
        f"{fila['UBICACION_ZONA']} ({fila['distancia_epicentro']:.1f} km)"
        for _, fila in ordenado.iterrows()
    ]
    colores = [
        "#dd6b20" if ubicacion == ubicacion_cercana else "#2b6cb0"
        for ubicacion in ordenado["UBICACION_ZONA"]
    ]
    barras = ax.barh(
        etiquetas_ubicacion,
        ordenado["riesgo_promedio"],
        color=colores,
    )

    for barra, (_, fila) in zip(barras, ordenado.iterrows()):
        ax.text(
            barra.get_width() + 0.5,
            barra.get_y() + barra.get_height() / 2,
            f"{fila['riesgo_promedio']:.1f} (n={int(fila['registros'])})",
            va="center",
            fontsize=8,
        )

    maximo = float(ordenado["riesgo_promedio"].max())
    ax.set_xlim(0, maximo * 1.2 if maximo > 0 else 1)
    ax.set_xlabel("RISK_SCORE promedio")
    ax.set_ylabel("Ubicación")
    ax.set_title("Riesgo promedio por ubicación")
    ax.grid(axis="x", linestyle="--", alpha=0.35)


def graficar_riesgo_por_taxonomia(
    resumen: pd.DataFrame, titulo_evento: str
) -> plt.Figure | None:
    if resumen.empty:
        return None

    ordenado = resumen.sort_values("riesgo_promedio", ascending=True)
    etiquetas = [
        taxonomia if len(taxonomia) <= 38 else taxonomia[:37] + "…"
        for taxonomia in ordenado["TAXONOMIA"].astype(str)
    ]
    fig, ax = plt.subplots(figsize=(12, max(6, len(ordenado) * 0.35)))
    barras = ax.barh(
        etiquetas, ordenado["riesgo_promedio"], color="#805ad5", alpha=0.88
    )

    for barra, (_, fila) in zip(barras, ordenado.iterrows()):
        tasa = fila["tasa_colapsos"]
        texto_tasa = "s/d" if pd.isna(tasa) else f"{tasa:.1%}"
        ax.text(
            barra.get_width() + 0.5,
            barra.get_y() + barra.get_height() / 2,
            f"riesgo {fila['riesgo_promedio']:.1f} | colapsos {texto_tasa} "
            f"(n={int(fila['registros'])})",
            va="center",
            fontsize=8,
        )

    maximo = float(ordenado["riesgo_promedio"].max())
    ax.set_xlim(0, maximo * 1.65 if maximo > 0 else 1)
    ax.set_xlabel("RISK_SCORE promedio")
    ax.set_ylabel("Taxonomía")
    ax.set_title(f"Riesgo promedio por taxonomía — {titulo_evento}")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def graficar_relacion(
    ax: plt.Axes,
    resumen: pd.DataFrame,
    columna_x: str,
    columna_y: str,
    etiqueta_x: str,
    etiqueta_y: str,
    ubicaciones_a_etiquetar: set[str],
    colorear_por_distancia: bool = False,
) -> float | None:
    columnas_requeridas = [columna_x, columna_y]
    if colorear_por_distancia:
        columnas_requeridas.append("distancia_epicentro")
    datos = (
        resumen.dropna(subset=columnas_requeridas)
        if not resumen.empty
        else resumen
    )
    if datos.empty:
        ax.text(
            0.5,
            0.5,
            "No hay datos suficientes",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xlabel(etiqueta_x)
        ax.set_ylabel(etiqueta_y)
        ax.grid(linestyle="--", alpha=0.3)
        return None

    if colorear_por_distancia:
        puntos = ax.scatter(
            datos[columna_x],
            datos[columna_y],
            c=datos["distancia_epicentro"],
            cmap="viridis",
            s=8 if len(datos) > 500 else 36,
            alpha=0.55 if len(datos) > 500 else 0.85,
            edgecolors="none" if len(datos) > 500 else "white",
            linewidths=0 if len(datos) > 500 else 0.5,
        )
        barra_color = ax.figure.colorbar(puntos, ax=ax)
        barra_color.set_label("Distancia al epicentro (km)")
    else:
        ax.scatter(
            datos[columna_x],
            datos[columna_y],
            color="#2b6cb0",
            s=8 if len(datos) > 500 else 36,
            alpha=0.55 if len(datos) > 500 else 0.8,
            edgecolors="none" if len(datos) > 500 else "white",
            linewidths=0 if len(datos) > 500 else 0.5,
        )
    if "UBICACION_ZONA" in datos.columns:
        for _, fila in datos.iterrows():
            ubicacion = str(fila["UBICACION_ZONA"])
            if ubicacion in ubicaciones_a_etiquetar:
                etiqueta = (
                    ubicacion if len(ubicacion) <= 20 else ubicacion[:19] + "…"
                )
                ax.annotate(
                    etiqueta,
                    (fila[columna_x], fila[columna_y]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                )

    correlacion = None
    if len(datos) >= 2 and datos[columna_x].nunique() > 1:
        correlacion = float(datos[columna_x].corr(datos[columna_y]))
        if np.isfinite(correlacion):
            pendiente, intercepto = np.polyfit(
                datos[columna_x], datos[columna_y], 1
            )
            x_linea = np.linspace(datos[columna_x].min(), datos[columna_x].max(), 100)
            ax.plot(
                x_linea,
                pendiente * x_linea + intercepto,
                color="#dd6b20",
                linestyle="--",
            )
            ax.text(
                0.04,
                0.96,
                f"r = {correlacion:.2f} | n = {len(datos)} puntos",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )

    ax.set_xlabel(etiqueta_x)
    ax.set_ylabel(etiqueta_y)
    ax.grid(linestyle="--", alpha=0.3)
    return correlacion


def crear_figuras_evento(ruta_riesgo: Path | str) -> list[tuple[str, plt.Figure]]:
    """Genera y retorna las figuras Matplotlib del evento sin llamar a plt.show()."""
    ruta_riesgo = Path(ruta_riesgo)
    ruta_info = ruta_riesgo.parent / "earthquake_information.csv"
    info = leer_informacion_evento(ruta_info)
    resumen, resumen_taxonomia = preparar_datos(ruta_riesgo, info)

    try:
        latitud_epicentro = float(info["Latitude (decimal degrees)"])
        longitud_epicentro = float(info["Longitude (decimal degrees)"])
    except (KeyError, ValueError) as error:
        raise ValueError("Faltan coordenadas válidas del epicentro.") from error

    evento = info.get("Event Name", ruta_riesgo.stem)
    magnitud = info.get("Mw", "N/D")
    profundidad = info.get("Depth (km)", "N/D")
    datos_gmf_site_model = preparar_comparacion_gmf_site_model(
        ruta_riesgo,
        latitud_epicentro,
        longitud_epicentro,
    )
    ubicacion_cercana = resumen.loc[
        resumen["distancia_epicentro"].idxmin()
    ]
    nombres_a_etiquetar = set(
        resumen.nlargest(5, "riesgo_promedio")["UBICACION_ZONA"].astype(str)
    )
    nombres_a_etiquetar.add(str(ubicacion_cercana["UBICACION_ZONA"]))

    figuras: list[tuple[str, plt.Figure]] = []

    fig_barras, ax_barras = plt.subplots(
        figsize=(11, max(6, len(resumen) * 0.32))
    )
    graficar_promedio_por_ubicacion(ax_barras, resumen)
    fig_barras.suptitle(
        f"{evento} | Mw {magnitud} | profundidad {profundidad} km\n"
        f"Epicentro: {latitud_epicentro:.3f}, {longitud_epicentro:.3f} | "
        f"Ubicación más cercana: {ubicacion_cercana['UBICACION_ZONA']} "
        f"({ubicacion_cercana['distancia_epicentro']:.1f} km)",
        fontsize=12,
    )
    fig_barras.tight_layout()
    figuras.append(("Riesgo por ubicación", fig_barras))

    fig_taxonomia = graficar_riesgo_por_taxonomia(resumen_taxonomia, evento)
    if fig_taxonomia is not None:
        figuras.append(("Riesgo por taxonomía", fig_taxonomia))

    fig_relaciones, axes = plt.subplots(1, 2, figsize=(14, 6), squeeze=False)
    ax_pga_vs30 = axes[0, 0]
    ax_pga_vs30.set_title(
        "PGA GMF vs Vs30 site_model (pareados <= "
        f"{MAX_DISTANCIA_GMF_SITE_KM:.0f} km)"
    )
    graficar_relacion(
        ax_pga_vs30,
        datos_gmf_site_model,
        "PGA_GMF_ASOCIADO",
        "VS30_SITE_MODEL",
        "PGA (mediana GMF)",
        "Vs30 de site_model (m/s)",
        set(),
        colorear_por_distancia=True,
    )

    ax_riesgo_distancia = axes[0, 1]
    ax_riesgo_distancia.set_title("Riesgo vs distancia al epicentro")
    graficar_relacion(
        ax_riesgo_distancia,
        resumen,
        "distancia_epicentro",
        "riesgo_promedio",
        "Distancia al epicentro (km)",
        "RISK_SCORE promedio",
        nombres_a_etiquetar,
    )

    fig_relaciones.suptitle(
        f"Relación entre fuentes del sitio y riesgo por ubicación — {evento}\n"
        "PGA vs Vs30 usa puntos de GMF/site_model, no promedios de localidades; "
        "la distancia se mide desde cada sitio al epicentro."
    )
    fig_relaciones.tight_layout()
    figuras.append(("PGA vs Vs30 y Distancia", fig_relaciones))

    return figuras


def graficar_evento(ruta_riesgo: Path) -> None:
    crear_figuras_evento(ruta_riesgo)
    plt.show()


def main() -> None:
    nombre = input(
        "Nombre del evento o CSV (ej. Kobe o risk_score_Kobe.csv): "
    )
    ruta_riesgo = buscar_archivo_riesgo(nombre)
    graficar_evento(ruta_riesgo)


if __name__ == "__main__":
    main()