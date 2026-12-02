import contextlib
import csv
import io
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

# Asegura que el directorio del script esté en sys.path para importar main, risk_score y graf
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    MATPLOTLIB_DISPONIBLE = True
except ImportError:
    plt = None
    FigureCanvasTkAgg = None
    NavigationToolbar2Tk = None
    MATPLOTLIB_DISPONIBLE = False

try:
    import main as backend_main
except ImportError:
    backend_main = None

try:
    import risk_score
except ImportError:
    risk_score = None

try:
    import graf
except ImportError:
    graf = None

# Polígonos simplificados de continentes (longitud, latitud) para referencia visual sin conexión
CONTINENTES_SIMPLIFICADOS = [
    # América del Norte
    [(-168, 65), (-140, 70), (-95, 72), (-60, 60), (-55, 47), (-75, 35), (-81, 25), (-97, 26), (-84, 9), (-78, 8), (-92, 15), (-105, 20), (-117, 32), (-125, 49), (-152, 60), (-168, 65)],
    # América del Sur
    [(-78, 9), (-62, 10), (-50, 1), (-35, -6), (-39, -18), (-48, -28), (-58, -38), (-66, -54), (-73, -53), (-71, -33), (-70, -18), (-81, -5), (-78, 9)],
    # Europa
    [(-9, 36), (3, 43), (-5, 48), (2, 51), (9, 54), (10, 58), (5, 62), (25, 71), (42, 67), (58, 68), (60, 52), (40, 45), (28, 41), (23, 37), (15, 38), (12, 44), (-9, 36)],
    # África
    [(-17, 15), (-6, 35), (10, 37), (32, 31), (43, 12), (51, 12), (40, -11), (35, -25), (20, -35), (17, -29), (12, -6), (9, 4), (-8, 5), (-17, 15)],
    # Asia
    [(28, 41), (40, 45), (60, 52), (58, 68), (105, 77), (170, 66), (160, 53), (140, 45), (130, 35), (121, 24), (108, 21), (103, 2), (98, 16), (88, 22), (77, 8), (68, 24), (56, 26), (48, 30), (35, 32), (28, 41)],
    # Japón (referencia)
    [(130, 31), (136, 34), (141, 41), (145, 44), (140, 43), (138, 37), (131, 34), (130, 31)],
    # Oceanía / Australia
    [(114, -22), (129, -14), (142, -11), (153, -28), (147, -38), (136, -35), (115, -34), (114, -22)],
]

# Claves excluidas de la lista general porque ya se muestran en la cabecera
CLAVES_EXCLUIDAS = {'Event Name', 'Mw', 'Local Date', 'Country', 'Region'}

# Traducción de métricas de impacto al español
TRADUCCIONES_IMPACTO = {
    'Fatalities': 'Fallecidos',
    'Injured': 'Heridos',
    'Displaced population': 'Desplazados',
    'Economic losses': 'Pérdidas económicas',
    'Insured losses': 'Pérdidas aseguradas',
    'Collapsed units': 'Unidades colapsadas',
    'Damaged units': 'Unidades dañadas',
    'Affected population': 'Población afectada',
    'Affected units': 'Unidades afectadas',
}


# Input  : points (list[tuple[float, float]]) - Lista de coordenadas (lat, lon)
# Output : list[tuple[float, float]] - Vértices ordenados (lat, lon) del polígono envolvente
# Calcula la envolvente convexa (Convex Hull) mediante el algoritmo Monotone Chain para delimitar el área de daño
def calcular_poligono_impacto(points):
    if not points:
        return []

    # Elimina coordenadas duplicadas redondeando a 6 decimales
    unicos_dict = {}
    for lat, lon in points:
        clave = f"{lat:.6f},{lon:.6f}"
        unicos_dict[clave] = (lat, lon)
    unicos = list(unicos_dict.values())

    # Si solo hay un punto único, genera un octágono de respaldo (~1.2 km)
    if len(unicos) == 1:
        clat, clon = unicos[0]
        radio = 0.011
        return [
            (clat + radio * math.sin(2 * math.pi * i / 8), clon + radio * math.cos(2 * math.pi * i / 8))
            for i in range(8)
        ]

    # Ordena por longitud (X) y luego por latitud (Y)
    unicos.sort(key=lambda p: (p[1], p[0]))

    def cruz(o, a, b):
        return (a[1] - o[1]) * (b[0] - o[0]) - (a[0] - o[0]) * (b[1] - o[1])

    inferior = []
    for p in unicos:
        while len(inferior) >= 2 and cruz(inferior[-2], inferior[-1], p) <= 0:
            inferior.pop()
        inferior.append(p)

    superior = []
    for p in reversed(unicos):
        while len(superior) >= 2 and cruz(superior[-2], superior[-1], p) <= 0:
            superior.pop()
        superior.append(p)

    hull = inferior[:-1] + superior[:-1]

    # Si todos los puntos están alineados, genera un rectángulo estrecho alrededor del segmento
    if len(hull) < 3:
        a, b = unicos[0], unicos[-1]
        dx = b[1] - a[1]
        dy = b[0] - a[0]
        dist = math.hypot(dx, dy)
        if dist == 0:
            return calcular_poligono_impacto([a])
        ancho = 0.008
        nx = -dy / dist * ancho
        ny = dx / dist * ancho
        return [
            (a[0] + ny, a[1] + nx),
            (b[0] + ny, b[1] + nx),
            (b[0] - ny, b[1] - nx),
            (a[0] - ny, a[1] - nx),
        ]

    return hull


# Input  : eq_path (str) - Ruta de la carpeta del terremoto seleccionado
# Output : list[tuple[float, float]] - Lista de coordenadas (lat, lon) extraídas del CSV consolidado
# Lee las últimas dos columnas de cada fila del archivo impacto_consolidado
def obtener_puntos_impacto(eq_path):
    if not os.path.isdir(eq_path):
        return []

    archivos = [
        os.path.join(eq_path, f)
        for f in sorted(os.listdir(eq_path))
        if f.startswith('impacto_consolidado') and os.path.isfile(os.path.join(eq_path, f))
    ]
    if not archivos:
        return []

    puntos = []
    try:
        with open(archivos[0], mode='r', encoding='utf-8', errors='replace', newline='') as f:
            lector = csv.DictReader(f)
            if lector.fieldnames:
                headers = {h.strip().lower(): h for h in lector.fieldnames}
                lat_col = headers.get('latitude') or headers.get('lat')
                lon_col = headers.get('longitude') or headers.get('lon') or headers.get('lng')
                if lat_col and lon_col:
                    for fila in lector:
                        try:
                            lat = float(fila[lat_col].strip())
                            lon = float(fila[lon_col].strip())
                            if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                                puntos.append((lat, lon))
                        except (ValueError, AttributeError):
                            continue
                    return puntos

        with open(archivos[0], mode='r', encoding='utf-8', errors='replace', newline='') as f:
            lector_raw = csv.reader(f)
            next(lector_raw, None)
            for fila in lector_raw:
                if len(fila) < 2:
                    continue
                try:
                    lat = float(fila[-2].strip())
                    lon = float(fila[-1].strip())
                    if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                        puntos.append((lat, lon))
                except ValueError:
                    continue
    except Exception as e:
        print(f"Error al leer puntos de impacto en {eq_path}: {e}")

    return puntos


# Input  : eq_path (str) - Ruta de la carpeta del terremoto seleccionado
# Output : list[tuple[float, float]] - Lista de coordenadas (lat, lon) de las estaciones de medición
# Usa risk_score.resolver_estaciones_evento cuando está disponible (Stations_USGS, Stations_Unique, etc.)
def obtener_estaciones(eq_path):
    if risk_score is not None:
        try:
            ruta_est = risk_score.resolver_estaciones_evento(Path(eq_path))
            if ruta_est is not None:
                df_st = risk_score.preparar_estaciones(ruta_est)
                return [
                    (float(lat), float(lon))
                    for lat, lon in zip(df_st['ST_LAT'], df_st['ST_LON'])
                    if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180
                ]
        except Exception as e:
            print(f"Error al leer estaciones con risk_score en {eq_path}: {e}")

    archivo_estaciones = os.path.join(eq_path, '3_Recording_Stations', 'Stations_Unique.csv')
    if not os.path.isfile(archivo_estaciones):
        return []

    estaciones = []
    try:
        with open(archivo_estaciones, mode='r', encoding='utf-8', errors='replace', newline='') as f:
            lector = csv.reader(f)
            cabecera = next(lector, None)
            if not cabecera:
                return []

            headers = [h.strip().upper() for h in cabecera]
            lon_idx = headers.index('LONGITUDE') if 'LONGITUDE' in headers else 2
            lat_idx = headers.index('LATITUDE') if 'LATITUDE' in headers else 3
            min_cols = max(lon_idx, lat_idx) + 1

            for fila in lector:
                if len(fila) < min_cols:
                    continue
                try:
                    lat = float(fila[lat_idx].strip())
                    lon = float(fila[lon_idx].strip())
                    if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                        estaciones.append((lat, lon))
                except ValueError:
                    continue
    except Exception as e:
        print(f"Error al leer estaciones en {eq_path}: {e}")

    return estaciones


# Input  : eq_path (str) - Ruta de la carpeta del terremoto seleccionado
# Output : dict | None - Resumen de métricas de risk_score_*.csv si existe
def obtener_resumen_riesgo(eq_path):
    ruta_riesgo = None
    if graf is not None:
        ruta_riesgo = graf.buscar_riesgo_en_evento(eq_path)
    else:
        archivos = sorted(Path(eq_path).glob("risk_score_*.csv"))
        ruta_riesgo = archivos[0] if archivos else None

    if ruta_riesgo is None or not ruta_riesgo.is_file():
        return None

    scores = []
    zonas_scores = {}
    fuente_pga = "N/D"
    fuente_vs30 = "N/D"

    try:
        with open(ruta_riesgo, mode='r', encoding='utf-8', errors='replace', newline='') as f:
            lector = csv.DictReader(f)
            for fila in lector:
                if fuente_pga == "N/D" and fila.get("FUENTE_PGA"):
                    fuente_pga = fila["FUENTE_PGA"].strip()
                if fuente_vs30 == "N/D" and fila.get("FUENTE_VS30"):
                    fuente_vs30 = fila["FUENTE_VS30"].strip()
                try:
                    val = float(fila.get("RISK_SCORE", ""))
                except (ValueError, TypeError):
                    continue
                if not math.isfinite(val):
                    continue
                scores.append(val)
                zona = (fila.get("UBICACION_ZONA") or "").strip()
                if zona:
                    zonas_scores.setdefault(zona, []).append(val)
    except Exception as e:
        print(f"Error al leer {ruta_riesgo}: {e}")
        return None

    if not scores:
        return None

    top_zonas = sorted(
        ((z, sum(vals) / len(vals)) for z, vals in zonas_scores.items()),
        key=lambda item: item[1],
        reverse=True,
    )[:3]

    return {
        'ruta_riesgo': ruta_riesgo,
        'registros': len(scores),
        'riesgo_promedio': sum(scores) / len(scores),
        'riesgo_maximo': max(scores),
        'fuente_pga': fuente_pga,
        'fuente_vs30': fuente_vs30,
        'top_zonas': top_zonas,
    }


# Input  : root_dir (str) - Directorio raíz del proyecto
# Output : list[dict] - Lista de diccionarios con los metadatos y coordenadas de cada terremoto
# Recorre datos_extraidos/<pais>/<terremoto> para construir el catálogo completo de eventos
def cargar_eventos(root_dir):
    events_dir = os.path.join(root_dir, 'datos_extraidos')
    if not os.path.isdir(events_dir):
        return []

    eventos = []
    for pais in sorted(os.listdir(events_dir)):
        ruta_pais = os.path.join(events_dir, pais)
        if not os.path.isdir(ruta_pais):
            continue

        for carpeta_eq in sorted(os.listdir(ruta_pais)):
            ruta_eq = os.path.join(ruta_pais, carpeta_eq)
            if not os.path.isdir(ruta_eq):
                continue

            archivo_info = os.path.join(ruta_eq, 'earthquake_information.csv')
            if not os.path.isfile(archivo_info):
                continue

            try:
                raw_info = {}
                with open(archivo_info, mode='r', encoding='utf-8', errors='replace', newline='') as f:
                    lector = csv.reader(f)
                    next(lector, None)
                    for fila in lector:
                        if len(fila) >= 2:
                            raw_info[fila[0].strip()] = fila[1].strip()

                try:
                    magnitud = float(raw_info.get('Mw', '0'))
                except ValueError:
                    magnitud = 0.0

                fecha = raw_info.get('Local Date', 'Desconocida')
                puntos_impacto = obtener_puntos_impacto(ruta_eq)

                # 1. Calcula el promedio de coordenadas desde el CSV consolidado
                if puntos_impacto:
                    lat_prom = sum(p[0] for p in puntos_impacto) / len(puntos_impacto)
                    lon_prom = sum(p[1] for p in puntos_impacto) / len(puntos_impacto)
                    coords = (lat_prom, lon_prom)
                else:
                    # 2. Usa earthquake_information.csv como respaldo
                    try:
                        lat = float(raw_info.get('Latitude (decimal degrees)', ''))
                        lon = float(raw_info.get('Longitude (decimal degrees)', ''))
                        coords = (lat, lon) if (math.isfinite(lat) and math.isfinite(lon)) else None
                    except ValueError:
                        coords = None

                if coords is not None:
                    eventos.append({
                        'country': pais,
                        'folder_name': carpeta_eq,
                        'folder_path': ruta_eq,
                        'event_name': raw_info.get('Event Name') or carpeta_eq,
                        'magnitude': magnitud,
                        'date': fecha,
                        'coordinates': coords,
                        'raw_info': raw_info,
                        'risk_summary': obtener_resumen_riesgo(ruta_eq),
                    })
            except Exception as e:
                print(f"Error al procesar {carpeta_eq}: {e}")

    return eventos


# Input  : master (tk.Tk), root_dir (str)
# Output : EmergencyEarthquakeApp - Aplicación en Tkinter con Mapa, Eventos, Gráficas y Simulador
class EmergencyEarthquakeApp:
    def __init__(self, master, root_dir):
        self.master = master
        self.root_dir = root_dir
        self.master.title("Monitor Sísmico - Modo de Emergencia (Python)")
        self.master.geometry("1240x760")
        self.master.configure(bg="#F7F9FC")

        # Estado general de datos
        self.eventos = []
        self.evento_seleccionado = None
        self.puntos_impacto_activos = []
        self.estaciones_activas = []
        self.poligono_activo = []

        # Estado de capas del mapa
        self.var_mostrar_pines = tk.BooleanVar(value=True)
        self.var_mostrar_impactos = tk.BooleanVar(value=True)
        self.var_mostrar_estaciones = tk.BooleanVar(value=True)

        # Estado de cámara del lienzo del mapa (proyección Web Mercator normalizada [0..1])
        self.center_x = 0.5
        self.center_y = 0.45
        self.zoom = 2.0
        self._drag_start = None
        self._pin_hitboxes = []

        # Estado de gráficas activas (para liberar figuras Matplotlib al cambiar de evento)
        self._figuras_activas = []

        # Estado del subproceso Python / hilo de cálculo (Simulador)
        self.proceso_python = None
        self.hilo_activo = None
        self.cola_logs = queue.Queue()
        self.procesados_count = 0

        self._configurar_estilos()
        self._construir_interfaz()
        self._recargar_eventos()
        self.master.protocol("WM_DELETE_WINDOW", self._al_cerrar)
        self.master.after(100, self._procesar_cola_logs)

    # Input  : ninguno
    # Output : None
    # Libera figuras Matplotlib pendientes y cierra la ventana principal
    def _al_cerrar(self):
        self._limpiar_graficas()
        self.master.destroy()

    # Input  : ninguno
    # Output : None
    # Configura la paleta de colores y estilos visuales base de ttk
    def _configurar_estilos(self):
        estilo = ttk.Style()
        estilo.theme_use('clam')
        estilo.configure('TNotebook', background='#F7F9FC', borderwidth=0)
        estilo.configure('TNotebook.Tab', padding=[18, 8], font=('Segoe UI', 10, 'bold'))
        estilo.configure('Card.TFrame', background='#FFFFFF', relief='solid', borderwidth=1)
        estilo.configure('Treeview', rowheight=28, font=('Segoe UI', 9))
        estilo.configure('Treeview.Heading', font=('Segoe UI', 9, 'bold'))

    # Input  : ninguno
    # Output : None
    # Crea las cuatro pestañas principales: Mapa, Eventos, Gráficas y Simulador
    def _construir_interfaz(self):
        self.notebook = ttk.Notebook(self.master)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.tab_mapa = tk.Frame(self.notebook, bg="#F7F9FC")
        self.tab_eventos = tk.Frame(self.notebook, bg="#F7F9FC")
        self.tab_graficas = tk.Frame(self.notebook, bg="#F7F9FC")
        self.tab_simulador = tk.Frame(self.notebook, bg="#F7F9FC")

        self.notebook.add(self.tab_mapa, text="  MAPA  ")
        self.notebook.add(self.tab_eventos, text="  EVENTOS  ")
        self.notebook.add(self.tab_graficas, text="  GRÁFICAS  ")
        self.notebook.add(self.tab_simulador, text="  SIMULADOR  ")

        self._construir_tab_mapa()
        self._construir_tab_eventos()
        self._construir_tab_graficas()
        self._construir_tab_simulador()

    # =========================================================================
    # PESTAÑA 1: MAPA INTERACTIVO Y MODAL DE INFORMACIÓN
    # =========================================================================

    # Input  : ninguno
    # Output : None
    # Construye el lienzo interactivo del mapa, los controles de capas y el panel lateral de detalles
    def _construir_tab_mapa(self):
        contenedor = tk.Frame(self.tab_mapa, bg="#F7F9FC")
        contenedor.pack(fill=tk.BOTH, expand=True)

        # Panel izquierdo: Mapa + barra de herramientas
        panel_izq = tk.Frame(contenedor, bg="#F7F9FC")
        panel_izq.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        barra_herramientas = tk.Frame(panel_izq, bg="#FFFFFF", bd=1, relief=tk.SOLID, padx=10, pady=6)
        barra_herramientas.pack(fill=tk.X, pady=(0, 6))

        tk.Button(barra_herramientas, text=" + ", font=('Segoe UI', 10, 'bold'), command=lambda: self._cambiar_zoom(1.4)).pack(side=tk.LEFT, padx=2)
        tk.Button(barra_herramientas, text=" - ", font=('Segoe UI', 10, 'bold'), command=lambda: self._cambiar_zoom(1 / 1.4)).pack(side=tk.LEFT, padx=2)
        tk.Button(barra_herramientas, text="Ajustar vista", font=('Segoe UI', 9), command=self._ajustar_vista_marcadores).pack(side=tk.LEFT, padx=(6, 16))

        tk.Checkbutton(
            barra_herramientas, text="Mostrar pines", variable=self.var_mostrar_pines,
            bg="#FFFFFF", fg="#2D3748", command=self._redibujar_mapa
        ).pack(side=tk.LEFT, padx=8)

        tk.Checkbutton(
            barra_herramientas, text="Impactos (Polígono/Puntos)", variable=self.var_mostrar_impactos,
            bg="#FFFFFF", fg="#E53E3E", font=('Segoe UI', 9, 'bold'), command=self._redibujar_mapa
        ).pack(side=tk.LEFT, padx=8)

        tk.Checkbutton(
            barra_herramientas, text="Estaciones de medición", variable=self.var_mostrar_estaciones,
            bg="#FFFFFF", fg="#3182CE", font=('Segoe UI', 9, 'bold'), command=self._redibujar_mapa
        ).pack(side=tk.LEFT, padx=8)

        self.canvas_mapa = tk.Canvas(panel_izq, bg="#EBF4FA", highlightthickness=1, highlightbackground="#CBD5E0")
        self.canvas_mapa.pack(fill=tk.BOTH, expand=True)

        # Eventos de ratón para arrastrar, hacer zoom y seleccionar pines
        self.canvas_mapa.bind("<ButtonPress-1>", self._al_presionar_mapa)
        self.canvas_mapa.bind("<B1-Motion>", self._al_arrastrar_mapa)
        self.canvas_mapa.bind("<MouseWheel>", self._al_rueda_mapa)
        self.canvas_mapa.bind("<Button-4>", lambda e: self._cambiar_zoom(1.25))
        self.canvas_mapa.bind("<Button-5>", lambda e: self._cambiar_zoom(1 / 1.25))
        self.canvas_mapa.bind("<Configure>", lambda e: self._redibujar_mapa())

        # Panel derecho: Equivalente a EventInfoModal
        panel_der = tk.Frame(contenedor, width=360, bg="#FFFFFF", bd=1, relief=tk.SOLID)
        panel_der.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        panel_der.pack_propagate(False)

        self.lbl_modal_titulo = tk.Label(
            panel_der, text="Seleccione un terremoto", font=('Segoe UI', 12, 'bold'),
            bg="#FFFFFF", fg="#2D3748", anchor="w", wraplength=330, justify=tk.LEFT
        )
        self.lbl_modal_titulo.pack(fill=tk.X, padx=14, pady=(14, 2))

        self.lbl_modal_subtitulo = tk.Label(
            panel_der, text="Haga clic en un pin azul del mapa o elija uno en la pestaña EVENTOS",
            font=('Segoe UI', 9), bg="#FFFFFF", fg="#718096", anchor="w", wraplength=330, justify=tk.LEFT
        )
        self.lbl_modal_subtitulo.pack(fill=tk.X, padx=14, pady=(0, 10))

        ttk.Separator(panel_der, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=12)

        # Área desplazable para resumen de riesgo, impacto y detalles
        canvas_info = tk.Canvas(panel_der, bg="#FFFFFF", highlightthickness=0)
        scrollbar_info = ttk.Scrollbar(panel_der, orient="vertical", command=canvas_info.yview)
        self.frame_info_contenido = tk.Frame(canvas_info, bg="#FFFFFF")

        self.frame_info_contenido.bind(
            "<Configure>",
            lambda e: canvas_info.configure(scrollregion=canvas_info.bbox("all"))
        )
        canvas_info.create_window((0, 0), window=self.frame_info_contenido, anchor="nw", width=335)
        canvas_info.configure(yscrollcommand=scrollbar_info.set)

        canvas_info.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=8)
        scrollbar_info.pack(side=tk.RIGHT, fill=tk.Y, pady=8)

    # Input  : lat (float), lon (float)
    # Output : tuple[float, float] - Coordenadas (sx, sy) en píxeles dentro del lienzo
    # Convierte latitud y longitud geográficas a coordenadas de pantalla mediante proyección Web Mercator
    def _geo_a_pantalla(self, lat, lon):
        w = max(self.canvas_mapa.winfo_width(), 1)
        h = max(self.canvas_mapa.winfo_height(), 1)
        escala = 500.0 * self.zoom

        wx = (lon + 180.0) / 360.0
        lat_clamp = max(-85.0, min(85.0, lat))
        lat_rad = math.radians(lat_clamp)
        wy = (1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0

        sx = (w / 2.0) + (wx - self.center_x) * escala
        sy = (h / 2.0) + (wy - self.center_y) * escala
        return sx, sy

    # Input  : factor (float) - Multiplicador de escala (>1 acerca, <1 aleja)
    # Output : None
    # Modifica el nivel de zoom respetando límites seguros y actualiza el dibujo del mapa
    def _cambiar_zoom(self, factor):
        self.zoom = max(1.0, min(500.0, self.zoom * factor))
        self._redibujar_mapa()

    # Input  : event (tk.Event)
    # Output : None
    # Gestiona el acercamiento o alejamiento mediante la rueda del ratón
    def _al_rueda_mapa(self, event):
        factor = 1.25 if event.delta > 0 else (1 / 1.25)
        self._cambiar_zoom(factor)

    # Input  : event (tk.Event)
    # Output : None
    # Detecta si se hizo clic sobre algún pin de terremoto o inicia el arrastre del mapa
    def _al_presionar_mapa(self, event):
        self._drag_start = (event.x, event.y)
        for px, py, radio, eq in reversed(self._pin_hitboxes):
            if math.hypot(event.x - px, event.y - py) <= radio + 4:
                self._seleccionar_evento(eq, centrar=False)
                return

    # Input  : event (tk.Event)
    # Output : None
    # Desplaza el centro de la cámara proporcionalmente al movimiento del ratón
    def _al_arrastrar_mapa(self, event):
        if not self._drag_start:
            return
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        self._drag_start = (event.x, event.y)

        escala = 500.0 * self.zoom
        self.center_x -= dx / escala
        self.center_y -= dy / escala
        self._redibujar_mapa()

    # Input  : ninguno
    # Output : None
    # Encuadra la cámara del mapa para mostrar todos los eventos cargados
    def _ajustar_vista_marcadores(self):
        if not self.eventos:
            self.center_x, self.center_y, self.zoom = 0.5, 0.45, 2.0
            self._redibujar_mapa()
            return

        lats = [e['coordinates'][0] for e in self.eventos]
        lons = [e['coordinates'][1] for e in self.eventos]
        lat_med = (min(lats) + max(lats)) / 2.0
        lon_med = (min(lons) + max(lons)) / 2.0

        self.center_x = (lon_med + 180.0) / 360.0
        lat_rad = math.radians(max(-85.0, min(85.0, lat_med)))
        self.center_y = (1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0

        span_lon = max(max(lons) - min(lons), 5.0)
        self.zoom = max(1.5, min(25.0, 260.0 / span_lon))
        self._redibujar_mapa()

    # Input  : evento (dict), centrar (bool)
    # Output : None
    # Carga los puntos de impacto, polígono, estaciones y risk_score del evento elegido
    def _seleccionar_evento(self, evento, centrar=True):
        evento['risk_summary'] = obtener_resumen_riesgo(evento['folder_path'])
        self.evento_seleccionado = evento
        self.puntos_impacto_activos = obtener_puntos_impacto(evento['folder_path'])
        self.estaciones_activas = obtener_estaciones(evento['folder_path'])
        self.poligono_activo = calcular_poligono_impacto(self.puntos_impacto_activos)

        if centrar:
            lat, lon = evento['coordinates']
            self.center_x = (lon + 180.0) / 360.0
            lat_rad = math.radians(max(-85.0, min(85.0, lat)))
            self.center_y = (1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0
            self.zoom = max(self.zoom, 35.0)

        self._actualizar_panel_detalles(evento)
        self._actualizar_tab_graficas(evento)
        self._redibujar_mapa()

    # Input  : ninguno
    # Output : None
    # Renderiza la cuadrícula geográfica, continentes, polígono de daño, puntos de impacto, estaciones y pines
    def _redibujar_mapa(self):
        c = self.canvas_mapa
        c.delete("all")
        self._pin_hitboxes.clear()

        w = max(c.winfo_width(), 1)
        h = max(c.winfo_height(), 1)

        # 1. Cuadrícula de meridianos y paralelos
        for lon in range(-180, 181, 30):
            x, _ = self._geo_a_pantalla(0, lon)
            if 0 <= x <= w:
                c.create_line(x, 0, x, h, fill="#D5E3EE", dash=(2, 4))
        for lat in range(-60, 81, 30):
            _, y = self._geo_a_pantalla(lat, 0)
            if 0 <= y <= h:
                c.create_line(0, y, w, y, fill="#D5E3EE", dash=(2, 4))

        # 2. Siluetas continentales de referencia
        for poli in CONTINENTES_SIMPLIFICADOS:
            coords_pantalla = []
            for lon, lat in poli:
                sx, sy = self._geo_a_pantalla(lat, lon)
                coords_pantalla.extend([sx, sy])
            if len(coords_pantalla) >= 6:
                c.create_polygon(coords_pantalla, fill="#F7FAFC", outline="#CBD5E0", width=1)

        # 3. Polígono ajustado y puntos individuales de impacto (rojo)
        if self.evento_seleccionado and self.var_mostrar_impactos.get():
            if len(self.poligono_activo) >= 3:
                verts = []
                for lat, lon in self.poligono_activo:
                    sx, sy = self._geo_a_pantalla(lat, lon)
                    verts.extend([sx, sy])
                c.create_polygon(verts, fill="#FEB2B2", outline="#E53E3E", width=2, stipple="gray25")

            # Dibuja los puntos individuales cuando el acercamiento es suficiente
            if self.zoom >= 12.0:
                for lat, lon in self.puntos_impacto_activos:
                    sx, sy = self._geo_a_pantalla(lat, lon)
                    if -10 <= sx <= w + 10 and -10 <= sy <= h + 10:
                        c.create_oval(sx - 3, sy - 3, sx + 3, sy + 3, fill="#E53E3E", outline="#9B2C2C")

        # 4. Estaciones de medición (azul)
        if self.evento_seleccionado and self.var_mostrar_estaciones.get() and self.zoom >= 8.0:
            for lat, lon in self.estaciones_activas:
                sx, sy = self._geo_a_pantalla(lat, lon)
                if -10 <= sx <= w + 10 and -10 <= sy <= h + 10:
                    c.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, fill="#3182CE", outline="#FFFFFF", width=1)

        # 5. Pines principales de cada terremoto
        eventos_a_dibujar = self.eventos if self.var_mostrar_pines.get() else (
            [self.evento_seleccionado] if self.evento_seleccionado else []
        )

        for eq in eventos_a_dibujar:
            lat, lon = eq['coordinates']
            sx, sy = self._geo_a_pantalla(lat, lon)
            if -30 <= sx <= w + 30 and -30 <= sy <= h + 30:
                es_sel = self.evento_seleccionado and eq['folder_path'] == self.evento_seleccionado['folder_path']
                radio = 10 if es_sel else 7
                color = "#E53E3E" if es_sel else "#4299E1"

                c.create_oval(sx - radio, sy - radio, sx + radio, sy + radio, fill="#FFFFFF", outline=color, width=3 if es_sel else 2)
                c.create_oval(sx - 3, sy - 3, sx + 3, sy + 3, fill=color, outline="")

                if es_sel or self.zoom >= 6.0:
                    c.create_text(
                        sx, sy - radio - 10,
                        text=f"M{eq['magnitude']:.1f} {eq['event_name']}",
                        font=('Segoe UI', 8, 'bold' if es_sel else 'normal'),
                        fill="#2D3748"
                    )

                self._pin_hitboxes.append((sx, sy, radio, eq))

        # Leyenda inferior de conteos del evento activo
        if self.evento_seleccionado:
            riesgo_txt = (
                f"{self.evento_seleccionado['risk_summary']['riesgo_promedio']:.1f}"
                if self.evento_seleccionado.get('risk_summary')
                else "N/D"
            )
            resumen = (
                f"Impactos: {len(self.puntos_impacto_activos)}  |  "
                f"Estaciones: {len(self.estaciones_activas)}  |  "
                f"Risk Score prom.: {riesgo_txt}  |  "
                f"Zoom: {self.zoom:.1f}x"
            )
            c.create_rectangle(8, h - 28, 520, h - 6, fill="#FFFFFF", outline="#CBD5E0")
            c.create_text(16, h - 17, text=resumen, anchor="w", font=('Segoe UI', 8, 'bold'), fill="#4A5568")

    # Input  : evento (dict) - Diccionario del evento sísmico seleccionado
    # Output : None
    # Rellena el panel derecho con el resumen de riesgo, resumen de impacto y detalles generales
    def _actualizar_panel_detalles(self, evento):
        self.lbl_modal_titulo.config(text=evento['event_name'])
        self.lbl_modal_subtitulo.config(text=f"M{evento['magnitude']:.1f}  ·  {evento['date']}  ·  {evento['country']}")

        for widget in self.frame_info_contenido.winfo_children():
            widget.destroy()

        # Sección: Resumen de Risk Score
        tk.Label(
            self.frame_info_contenido, text="ÍNDICE DE RIESGO (RISK_SCORE)",
            font=('Segoe UI', 8, 'bold'), bg="#FFFFFF", fg="#A0AEC0", anchor="w"
        ).pack(fill=tk.X, pady=(4, 6))

        resumen_riesgo = evento.get('risk_summary')
        if resumen_riesgo:
            tarjetas = [
                ("Riesgo promedio", f"{resumen_riesgo['riesgo_promedio']:.1f}"),
                ("Riesgo máximo", f"{resumen_riesgo['riesgo_maximo']:.1f}"),
                ("Registros evaluados", str(resumen_riesgo['registros'])),
            ]
            for etiqueta, valor in tarjetas:
                fila = tk.Frame(self.frame_info_contenido, bg="#EBF8FF", padx=8, pady=5)
                fila.pack(fill=tk.X, pady=2)
                tk.Label(fila, text=etiqueta, font=('Segoe UI', 9), bg="#EBF8FF", fg="#2D3748").pack(side=tk.LEFT)
                tk.Label(fila, text=valor, font=('Segoe UI', 9, 'bold'), bg="#EBF8FF", fg="#2B6CB0").pack(side=tk.RIGHT)

            tk.Label(
                self.frame_info_contenido,
                text=f"PGA: {resumen_riesgo['fuente_pga']}\nVs30: {resumen_riesgo['fuente_vs30']}",
                font=('Segoe UI', 8), bg="#FFFFFF", fg="#4A5568", anchor="w", justify=tk.LEFT, wraplength=315
            ).pack(fill=tk.X, pady=(4, 4))

            if resumen_riesgo['top_zonas']:
                top_texto = " | ".join(f"{z} ({s:.1f})" for z, s in resumen_riesgo['top_zonas'])
                tk.Label(
                    self.frame_info_contenido,
                    text=f"Zonas críticas: {top_texto}",
                    font=('Segoe UI', 8, 'bold'), bg="#FFFFFF", fg="#C53030",
                    anchor="w", justify=tk.LEFT, wraplength=315
                ).pack(fill=tk.X, pady=(0, 6))

            tk.Button(
                self.frame_info_contenido, text="Ver gráficas (graf.py)",
                bg="#805AD5", fg="#FFFFFF", font=('Segoe UI', 9, 'bold'),
                relief=tk.FLAT, padx=10, pady=5,
                command=self._abrir_graficas_evento_actual
            ).pack(fill=tk.X, pady=(2, 4))
        else:
            tk.Label(
                self.frame_info_contenido, text="Aún no se ha generado risk_score_*.csv para este evento.",
                font=('Segoe UI', 9), bg="#FFFFFF", fg="#718096", anchor="w", wraplength=315, justify=tk.LEFT
            ).pack(fill=tk.X, pady=2)
            if risk_score is not None:
                tk.Button(
                    self.frame_info_contenido, text="Calcular risk_score ahora",
                    bg="#3182CE", fg="#FFFFFF", font=('Segoe UI', 9, 'bold'),
                    relief=tk.FLAT, padx=10, pady=5,
                    command=lambda: self._calcular_risk_score_evento(evento)
                ).pack(fill=tk.X, pady=(4, 4))

        ttk.Separator(self.frame_info_contenido, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        raw_info = evento['raw_info']
        claves_impacto = [
            k for k in raw_info.keys()
            if k in TRADUCCIONES_IMPACTO or any(p in k.lower() for p in ('population', 'units', 'losses'))
        ]
        claves_detalle = [
            k for k, v in raw_info.items()
            if k not in CLAVES_EXCLUIDAS and k not in claves_impacto and v.strip()
        ]

        # Sección: Resumen de impacto
        tk.Label(
            self.frame_info_contenido, text="RESUMEN DE IMPACTO",
            font=('Segoe UI', 8, 'bold'), bg="#FFFFFF", fg="#A0AEC0", anchor="w"
        ).pack(fill=tk.X, pady=(0, 6))

        if not claves_impacto:
            tk.Label(
                self.frame_info_contenido, text="Sin métricas de impacto registradas.",
                font=('Segoe UI', 9), bg="#FFFFFF", fg="#718096", anchor="w"
            ).pack(fill=tk.X, pady=2)
        else:
            for k in claves_impacto:
                etiqueta = TRADUCCIONES_IMPACTO.get(k, k.replace(' population', '').replace(' units', ''))
                fila = tk.Frame(self.frame_info_contenido, bg="#F7FAFC", padx=8, pady=5)
                fila.pack(fill=tk.X, pady=2)
                tk.Label(fila, text=etiqueta, font=('Segoe UI', 9), bg="#F7FAFC", fg="#2D3748").pack(side=tk.LEFT)
                tk.Label(fila, text=raw_info[k], font=('Segoe UI', 9, 'bold'), bg="#F7FAFC", fg="#E53E3E").pack(side=tk.RIGHT)

        ttk.Separator(self.frame_info_contenido, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        # Sección: Detalles del evento
        tk.Label(
            self.frame_info_contenido, text="DETALLES DEL EVENTO",
            font=('Segoe UI', 8, 'bold'), bg="#FFFFFF", fg="#A0AEC0", anchor="w"
        ).pack(fill=tk.X, pady=(0, 6))

        for k in claves_detalle:
            fila = tk.Frame(self.frame_info_contenido, bg="#FFFFFF")
            fila.pack(fill=tk.X, pady=2)
            tk.Label(
                fila, text=f"{k}:", font=('Segoe UI', 8, 'bold'),
                bg="#FFFFFF", fg="#718096", width=18, anchor="nw", wraplength=125, justify=tk.LEFT
            ).pack(side=tk.LEFT)
            tk.Label(
                fila, text=raw_info[k], font=('Segoe UI', 8),
                bg="#FFFFFF", fg="#2D3748", anchor="nw", wraplength=190, justify=tk.LEFT
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    # =========================================================================
    # PESTAÑA 2: EXPLORADOR Y FILTRO DE EVENTOS
    # =========================================================================

    # Input  : ninguno
    # Output : None
    # Construye la barra de búsqueda por nombre, el filtro por país y la tabla de terremotos
    def _construir_tab_eventos(self):
        cabecera = tk.Frame(self.tab_eventos, bg="#F7F9FC")
        cabecera.pack(fill=tk.X, pady=(4, 10))

        tk.Label(cabecera, text="EVENTOS SÍSMICOS", font=('Segoe UI', 14, 'bold'), bg="#F7F9FC", fg="#2D3748").pack(side=tk.LEFT)
        self.lbl_contador_eventos = tk.Label(cabecera, text="0 encontrados", font=('Segoe UI', 9, 'bold'), bg="#EBF8FF", fg="#3182CE", padx=8, pady=3)
        self.lbl_contador_eventos.pack(side=tk.LEFT, padx=12)

        tk.Button(cabecera, text="Actualizar lista", command=self._recargar_eventos).pack(side=tk.RIGHT)

        # Barra de filtros
        filtros = tk.Frame(self.tab_eventos, bg="#FFFFFF", bd=1, relief=tk.SOLID, padx=10, pady=8)
        filtros.pack(fill=tk.X, pady=(0, 10))

        tk.Label(filtros, text="Buscar:", bg="#FFFFFF", fg="#4A5568").pack(side=tk.LEFT, padx=(0, 6))
        self.var_busqueda = tk.StringVar()
        self.var_busqueda.trace_add("write", lambda *_: self._filtrar_tabla_eventos())
        tk.Entry(filtros, textvariable=self.var_busqueda, width=28).pack(side=tk.LEFT, padx=(0, 16))

        tk.Label(filtros, text="País:", bg="#FFFFFF", fg="#4A5568").pack(side=tk.LEFT, padx=(0, 6))
        self.var_pais = tk.StringVar(value="Todos los países")
        self.combo_paises = ttk.Combobox(filtros, textvariable=self.var_pais, state="readonly", width=22)
        self.combo_paises.pack(side=tk.LEFT)
        self.combo_paises.bind("<<ComboboxSelected>>", lambda e: self._filtrar_tabla_eventos())

        tk.Button(
            filtros, text="Ver gráficas", bg="#805AD5", fg="#FFFFFF",
            font=('Segoe UI', 9, 'bold'), relief=tk.FLAT, padx=12, pady=4,
            command=self._abrir_graficas_desde_tabla
        ).pack(side=tk.RIGHT, padx=(6, 0))

        tk.Button(
            filtros, text="Ver seleccionado en el mapa", bg="#4299E1", fg="#FFFFFF",
            font=('Segoe UI', 9, 'bold'), relief=tk.FLAT, padx=12, pady=4,
            command=self._abrir_evento_desde_tabla
        ).pack(side=tk.RIGHT)

        # Tabla de resultados
        columnas = ("magnitud", "nombre", "fecha", "pais", "riesgo")
        self.tabla_eventos = ttk.Treeview(self.tab_eventos, columns=columnas, show="headings")
        self.tabla_eventos.heading("magnitud", text="Magnitud")
        self.tabla_eventos.heading("nombre", text="Nombre del Evento")
        self.tabla_eventos.heading("fecha", text="Fecha Local")
        self.tabla_eventos.heading("pais", text="País")
        self.tabla_eventos.heading("riesgo", text="Riesgo Prom.")

        self.tabla_eventos.column("magnitud", width=90, anchor=tk.CENTER)
        self.tabla_eventos.column("nombre", width=400)
        self.tabla_eventos.column("fecha", width=160, anchor=tk.CENTER)
        self.tabla_eventos.column("pais", width=160, anchor=tk.CENTER)
        self.tabla_eventos.column("riesgo", width=110, anchor=tk.CENTER)

        scroll_tabla = ttk.Scrollbar(self.tab_eventos, orient=tk.VERTICAL, command=self.tabla_eventos.yview)
        self.tabla_eventos.configure(yscrollcommand=scroll_tabla.set)

        self.tabla_eventos.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_tabla.pack(side=tk.RIGHT, fill=tk.Y)

        self.tabla_eventos.bind("<Double-1>", lambda e: self._abrir_evento_desde_tabla())

    # Input  : ninguno
    # Output : None
    # Vuelve a leer los archivos CSV del disco y actualiza tanto la tabla como el mapa
    def _recargar_eventos(self):
        self.eventos = cargar_eventos(self.root_dir)
        paises = sorted({e['country'] for e in self.eventos})
        self.combo_paises['values'] = ["Todos los países"] + paises
        self.var_pais.set("Todos los países")
        self._filtrar_tabla_eventos()
        self._ajustar_vista_marcadores()
        if self.evento_seleccionado is not None:
            ruta_actual = self.evento_seleccionado['folder_path']
            for eq in self.eventos:
                if eq['folder_path'] == ruta_actual:
                    self._seleccionar_evento(eq, centrar=False)
                    break

    # Input  : ninguno
    # Output : None
    # Aplica los criterios de búsqueda por texto y país sobre la lista cargada de eventos
    def _filtrar_tabla_eventos(self):
        texto = self.var_busqueda.get().strip().lower()
        pais = self.var_pais.get()

        self.tabla_eventos.delete(*self.tabla_eventos.get_children())
        self._eventos_filtrados = []

        for eq in self.eventos:
            if texto and texto not in eq['event_name'].lower():
                continue
            if pais != "Todos los países" and eq['country'] != pais:
                continue

            resumen = eq.get('risk_summary')
            riesgo_str = f"{resumen['riesgo_promedio']:.1f}" if resumen else "—"

            idx = len(self._eventos_filtrados)
            self._eventos_filtrados.append(eq)
            self.tabla_eventos.insert(
                "", tk.END, iid=str(idx),
                values=(f"M{eq['magnitude']:.1f}", eq['event_name'], eq['date'], eq['country'], riesgo_str)
            )

        self.lbl_contador_eventos.config(text=f"{len(self._eventos_filtrados)} encontrados")

    # Input  : ninguno
    # Output : None
    # Toma el evento seleccionado en la tabla, cambia a la pestaña Mapa y lo centra en pantalla
    def _abrir_evento_desde_tabla(self):
        seleccion = self.tabla_eventos.selection()
        if not seleccion:
            messagebox.showinfo("Aviso", "Seleccione primero un evento de la lista.")
            return
        eq = self._eventos_filtrados[int(seleccion[0])]
        self.notebook.select(self.tab_mapa)
        self._seleccionar_evento(eq, centrar=True)

    # Input  : ninguno
    # Output : None
    # Toma el evento seleccionado en la tabla, cambia a la pestaña Gráficas y renderiza graf.py
    def _abrir_graficas_desde_tabla(self):
        seleccion = self.tabla_eventos.selection()
        if not seleccion:
            messagebox.showinfo("Aviso", "Seleccione primero un evento de la lista.")
            return
        eq = self._eventos_filtrados[int(seleccion[0])]
        self._seleccionar_evento(eq, centrar=True)
        self.notebook.select(self.tab_graficas)

    # =========================================================================
    # PESTAÑA 3: GRÁFICAS (INTEGRACIÓN CON GRAF.PY)
    # =========================================================================

    # Input  : ninguno
    # Output : None
    # Construye la pestaña de gráficas embebidas usando graf.py y Matplotlib TkAgg
    def _construir_tab_graficas(self):
        cabecera = tk.Frame(self.tab_graficas, bg="#F7F9FC")
        cabecera.pack(fill=tk.X, pady=(4, 10))

        self.lbl_graf_titulo = tk.Label(
            cabecera, text="GRÁFICAS DE RIESGO (graf.py)",
            font=('Segoe UI', 14, 'bold'), bg="#F7F9FC", fg="#2D3748"
        )
        self.lbl_graf_titulo.pack(side=tk.LEFT)

        self.lbl_graf_evento = tk.Label(
            cabecera, text="Ningún evento seleccionado",
            font=('Segoe UI', 9, 'bold'), bg="#EDF2F7", fg="#4A5568", padx=10, pady=3
        )
        self.lbl_graf_evento.pack(side=tk.LEFT, padx=12)

        self.btn_calc_riesgo_graf = tk.Button(
            cabecera, text="Calcular / recalcular risk_score",
            bg="#3182CE", fg="#FFFFFF", font=('Segoe UI', 9, 'bold'),
            relief=tk.FLAT, padx=10, pady=4,
            command=lambda: self._calcular_risk_score_evento(self.evento_seleccionado)
        )
        self.btn_calc_riesgo_graf.pack(side=tk.RIGHT, padx=(6, 0))

        tk.Button(
            cabecera, text="Actualizar gráficas",
            relief=tk.GROOVE, padx=10, pady=4,
            command=lambda: self._actualizar_tab_graficas(self.evento_seleccionado)
        ).pack(side=tk.RIGHT)

        self.contenedor_graficas = tk.Frame(self.tab_graficas, bg="#FFFFFF", bd=1, relief=tk.SOLID)
        self.contenedor_graficas.pack(fill=tk.BOTH, expand=True)

        self._mostrar_mensaje_graficas("Seleccione un evento en MAPA o EVENTOS para visualizar sus gráficas.")

    # Input  : ninguno
    # Output : None
    # Cierra figuras Matplotlib previas y limpia los widgets del contenedor de gráficas
    def _limpiar_graficas(self):
        if plt is not None:
            for fig in self._figuras_activas:
                try:
                    plt.close(fig)
                except Exception:
                    pass
        self._figuras_activas.clear()
        if hasattr(self, 'contenedor_graficas'):
            for widget in self.contenedor_graficas.winfo_children():
                widget.destroy()

    # Input  : mensaje (str)
    # Output : None
    # Muestra un mensaje centrado en la pestaña de gráficas cuando no hay figuras que renderizar
    def _mostrar_mensaje_graficas(self, mensaje):
        self._limpiar_graficas()
        tk.Label(
            self.contenedor_graficas, text=mensaje,
            font=('Segoe UI', 11), bg="#FFFFFF", fg="#718096",
            wraplength=650, justify=tk.CENTER
        ).pack(expand=True, padx=24, pady=24)

    # Input  : evento (dict | None)
    # Output : None
    # Genera las figuras con graf.crear_figuras_evento y las embebe en sub-pestañas TkAgg
    def _actualizar_tab_graficas(self, evento):
        if evento is None:
            self.lbl_graf_evento.config(text="Ningún evento seleccionado", bg="#EDF2F7", fg="#4A5568")
            self._mostrar_mensaje_graficas("Seleccione un evento en MAPA o EVENTOS para visualizar sus gráficas.")
            return

        self.lbl_graf_evento.config(
            text=f"{evento['event_name']} (M{evento['magnitude']:.1f})",
            bg="#EBF8FF", fg="#2B6CB0"
        )

        if not MATPLOTLIB_DISPONIBLE:
            self._mostrar_mensaje_graficas(
                "Matplotlib (backend TkAgg) no está disponible en este entorno Python."
            )
            return

        if graf is None:
            self._mostrar_mensaje_graficas(
                "No se encontró el módulo graf.py en el directorio del proyecto."
            )
            return

        ruta_riesgo = graf.buscar_riesgo_en_evento(evento['folder_path'])
        if ruta_riesgo is None:
            self._mostrar_mensaje_graficas(
                f"No existe risk_score_*.csv para '{evento['event_name']}'.\n"
                "Use 'Calcular / recalcular risk_score' o ejecute el Simulador."
            )
            return

        self._limpiar_graficas()

        try:
            figuras = graf.crear_figuras_evento(ruta_riesgo)
        except Exception as exc:
            self._mostrar_mensaje_graficas(f"No se pudieron generar las gráficas para este evento:\n{exc}")
            return

        if not figuras:
            self._mostrar_mensaje_graficas("graf.py no devolvió figuras para este evento.")
            return

        sub_notebook = ttk.Notebook(self.contenedor_graficas)
        sub_notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        for titulo, fig in figuras:
            self._figuras_activas.append(fig)
            marco = tk.Frame(sub_notebook, bg="#FFFFFF")
            sub_notebook.add(marco, text=f"  {titulo}  ")

            canvas = FigureCanvasTkAgg(fig, master=marco)
            toolbar = NavigationToolbar2Tk(canvas, marco)
            toolbar.update()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            canvas.draw()

    # Input  : ninguno
    # Output : None
    # Cambia a la pestaña de Gráficas para el evento actualmente seleccionado
    def _abrir_graficas_evento_actual(self):
        if self.evento_seleccionado is None:
            messagebox.showinfo("Aviso", "Seleccione primero un evento.")
            return
        self._actualizar_tab_graficas(self.evento_seleccionado)
        self.notebook.select(self.tab_graficas)

    # Input  : evento (dict | None)
    # Output : None
    # Calcula el risk_score_*.csv para un evento individual usando risk_score.procesar_evento
    def _calcular_risk_score_evento(self, evento):
        if evento is None:
            messagebox.showinfo("Aviso", "Seleccione primero un evento.")
            return
        if risk_score is None:
            messagebox.showerror("Error", "No se encontró el módulo risk_score.py.")
            return

        carpeta = Path(evento['folder_path'])
        impacto_path = risk_score.buscar_impacto_evento(carpeta)
        if impacto_path is None:
            messagebox.showwarning(
                "Sin datos de impacto",
                f"No se encontró impacto_consolidado_*.csv en:\n{carpeta}\n\n"
                "Ejecute primero el análisis completo en la pestaña SIMULADOR."
            )
            return

        try:
            salida = risk_score.procesar_evento(impacto_path)
            if salida is None:
                messagebox.showwarning(
                    "No generado",
                    "El evento no tiene suficientes fuentes (GMF/site_model o estaciones) para calcular risk_score."
                )
                return
            self._seleccionar_evento(evento, centrar=False)
            self._filtrar_tabla_eventos()
            messagebox.showinfo("Listo", f"Risk score generado:\n{salida.name}")
        except Exception as exc:
            messagebox.showerror("Error", f"Falló el cálculo de risk_score:\n{exc}")

    # =========================================================================
    # PESTAÑA 4: SIMULADOR (EJECUCIÓN DE MAIN.PY / RISK_SCORE.PY Y CONSOLA)
    # =========================================================================

    # Input  : ninguno
    # Output : None
    # Construye los controles para ejecutar main.py o risk_score.py y la consola oscura de registros
    def _construir_tab_simulador(self):
        cabecera = tk.Frame(self.tab_simulador, bg="#F7F9FC")
        cabecera.pack(fill=tk.X, pady=(4, 10))

        tk.Label(cabecera, text="SIMULADOR BACKEND", font=('Segoe UI', 14, 'bold'), bg="#F7F9FC", fg="#2D3748").pack(side=tk.LEFT)
        self.lbl_estado_sim = tk.Label(cabecera, text="Listo para ejecutar", font=('Segoe UI', 9, 'bold'), bg="#E6FFFA", fg="#2C7A7B", padx=10, pady=3)
        self.lbl_estado_sim.pack(side=tk.LEFT, padx=14)

        self.lbl_procesados = tk.Label(cabecera, text="Procesados: 0", font=('Segoe UI', 10, 'bold'), bg="#F7F9FC", fg="#2D3748")
        self.lbl_procesados.pack(side=tk.RIGHT)

        estado_modulos = (
            f"main.py: {'OK' if backend_main is not None or os.path.isfile(os.path.join(self.root_dir, 'main.py')) else 'NO'}  |  "
            f"risk_score.py: {'OK' if risk_score is not None else 'NO'}  |  "
            f"graf.py: {'OK' if graf is not None else 'NO'}"
        )
        info_entorno = tk.Frame(self.tab_simulador, bg="#EDF2F7", bd=1, relief=tk.SOLID, padx=10, pady=8)
        info_entorno.pack(fill=tk.X, pady=(0, 10))
        tk.Label(info_entorno, text=f"Directorio raíz detectado: {self.root_dir}", font=('Consolas', 9), bg="#EDF2F7", fg="#2D3748").pack(anchor="w")
        tk.Label(info_entorno, text=f"Módulos integrados: {estado_modulos}", font=('Consolas', 9), bg="#EDF2F7", fg="#4A5568").pack(anchor="w")

        controles = tk.Frame(self.tab_simulador, bg="#F7F9FC")
        controles.pack(fill=tk.X, pady=(0, 10))

        self.btn_ejecutar = tk.Button(
            controles, text="▶ Ejecutar análisis (main.py)", bg="#3182CE", fg="#FFFFFF",
            font=('Segoe UI', 9, 'bold'), relief=tk.FLAT, padx=14, pady=6, command=self._iniciar_simulacion
        )
        self.btn_ejecutar.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_recalcular_riesgo = tk.Button(
            controles, text="▶ Solo recalcular risk_score", bg="#805AD5", fg="#FFFFFF",
            font=('Segoe UI', 9, 'bold'), relief=tk.FLAT, padx=14, pady=6, command=self._iniciar_calculo_risk_scores
        )
        self.btn_recalcular_riesgo.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_cancelar = tk.Button(
            controles, text="■ Cancelar", bg="#E53E3E", fg="#FFFFFF",
            font=('Segoe UI', 9, 'bold'), relief=tk.FLAT, padx=14, pady=6, state=tk.DISABLED, command=self._cancelar_simulacion
        )
        self.btn_cancelar.pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            controles, text="Abrir carpeta datos_extraidos", relief=tk.GROOVE, padx=12, pady=5,
            command=self._abrir_carpeta_salida
        ).pack(side=tk.LEFT)

        # Consola de salida estilo terminal
        frame_consola = tk.Frame(self.tab_simulador, bg="#1E1E1E", bd=1, relief=tk.SOLID)
        frame_consola.pack(fill=tk.BOTH, expand=True)

        self.txt_consola = tk.Text(
            frame_consola, bg="#1E1E1E", fg="#D4D4D4", font=('Consolas', 10),
            state=tk.DISABLED, wrap=tk.WORD, padx=10, pady=10
        )
        scroll_consola = ttk.Scrollbar(frame_consola, orient=tk.VERTICAL, command=self.txt_consola.yview)
        self.txt_consola.configure(yscrollcommand=scroll_consola.set)

        self.txt_consola.tag_config("stderr", foreground="#F48771")
        self.txt_consola.tag_config("warning", foreground="#DCDCAA")
        self.txt_consola.tag_config("cmd", foreground="#569CD6")
        self.txt_consola.tag_config("ok", foreground="#68D391")

        self.txt_consola.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_consola.pack(side=tk.RIGHT, fill=tk.Y)

    # Input  : ninguno
    # Output : None
    # Lanza main.py en un hilo secundario para transmitir su salida sin bloquear la ventana
    def _iniciar_simulacion(self):
        if self.proceso_python is not None or (self.hilo_activo is not None and self.hilo_activo.is_alive()):
            return

        script_main = os.path.join(self.root_dir, 'main.py')
        if not os.path.isfile(script_main):
            messagebox.showerror("Error", f"No se encontró main.py en:\n{self.root_dir}")
            return

        self.txt_consola.config(state=tk.NORMAL)
        self.txt_consola.delete("1.0", tk.END)
        self.txt_consola.config(state=tk.DISABLED)

        self.procesados_count = 0
        self.lbl_procesados.config(text="Procesados: 0")
        self.lbl_estado_sim.config(text="Ejecutando análisis…", bg="#EBF8FF", fg="#3182CE")
        self.btn_ejecutar.config(state=tk.DISABLED)
        self.btn_recalcular_riesgo.config(state=tk.DISABLED)
        self.btn_cancelar.config(state=tk.NORMAL)

        self.hilo_activo = threading.Thread(target=self._hilo_ejecucion_python, daemon=True)
        self.hilo_activo.start()

    # Input  : ninguno
    # Output : None
    # Ejecuta risk_score.generar_todos en un hilo secundario sin re-ejecutar geocodificación
    def _iniciar_calculo_risk_scores(self):
        if self.proceso_python is not None or (self.hilo_activo is not None and self.hilo_activo.is_alive()):
            return
        if risk_score is None:
            messagebox.showerror("Error", "No se encontró el módulo risk_score.py.")
            return

        self.txt_consola.config(state=tk.NORMAL)
        self.txt_consola.delete("1.0", tk.END)
        self.txt_consola.config(state=tk.DISABLED)

        self.lbl_estado_sim.config(text="Recalculando risk_score…", bg="#FAF5FF", fg="#6B46C1")
        self.btn_ejecutar.config(state=tk.DISABLED)
        self.btn_recalcular_riesgo.config(state=tk.DISABLED)
        self.btn_cancelar.config(state=tk.DISABLED)

        self.hilo_activo = threading.Thread(target=self._hilo_calculo_risk_scores, daemon=True)
        self.hilo_activo.start()

    # Input  : ninguno
    # Output : None
    # Ejecuta risk_score.generar_todos capturando stdout/stderr hacia la consola del Simulador
    def _hilo_calculo_risk_scores(self):
        self.cola_logs.put(("log", f">>> Ejecutando risk_score.generar_todos({self.root_dir})\n"))
        buffer = io.StringIO()
        codigo = 0
        try:
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                risk_score.generar_todos(Path(self.root_dir))
        except Exception as exc:
            buffer.write(f"[stderr] Error en risk_score.generar_todos: {exc}\n")
            codigo = -1
        for linea in buffer.getvalue().splitlines(keepends=True):
            self.cola_logs.put(("log", linea))
        self.cola_logs.put(("fin", codigo))

    # Input  : ninguno
    # Output : None
    # Ejecuta el subproceso Python y encola cada línea recibida por stdout/stderr
    def _hilo_ejecucion_python(self):
        entorno = os.environ.copy()
        entorno['PYTHONUNBUFFERED'] = '1'
        entorno['PYTHONIOENCODING'] = 'utf-8'
        entorno['PYTHONUTF8'] = '1'

        self.cola_logs.put(("log", f">>> Intérprete Python: {sys.executable}\n"))
        self.cola_logs.put(("log", f">>> Directorio raíz: {self.root_dir}\n"))

        try:
            self.proceso_python = subprocess.Popen(
                [sys.executable, "-u", "main.py"],
                cwd=self.root_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=entorno,
            )

            for linea in self.proceso_python.stdout:
                self.cola_logs.put(("log", linea))

            codigo = self.proceso_python.wait()
            self.cola_logs.put(("fin", codigo))
        except Exception as e:
            self.cola_logs.put(("log", f"[stderr] Error crítico al lanzar Python: {e}\n"))
            self.cola_logs.put(("fin", -1))

    # Input  : ninguno
    # Output : None
    # Detiene forzadamente el subproceso activo si el usuario solicita cancelar
    def _cancelar_simulacion(self):
        if self.proceso_python is not None:
            self.cola_logs.put(("log", ">>> Enviando señal de cancelación…\n"))
            self.proceso_python.terminate()

    # Input  : ninguno
    # Output : None
    # Consume periódicamente los mensajes encolados por el hilo de ejecución y actualiza la consola
    def _procesar_cola_logs(self):
        while not self.cola_logs.empty():
            tipo, dato = self.cola_logs.get_nowait()
            if tipo == "log":
                self._agregar_linea_consola(dato)
                if re.match(r'^(.+?)\s+finished$', dato.strip()):
                    self.procesados_count += 1
                    self.lbl_procesados.config(text=f"Procesados: {self.procesados_count}")
            elif tipo == "fin":
                self.proceso_python = None
                self.hilo_activo = None
                self.btn_ejecutar.config(state=tk.NORMAL)
                self.btn_recalcular_riesgo.config(state=tk.NORMAL)
                self.btn_cancelar.config(state=tk.DISABLED)
                if dato == 0:
                    self.lbl_estado_sim.config(text="Análisis finalizado correctamente", bg="#F0FFF4", fg="#2F855A")
                    self._recargar_eventos()
                else:
                    self.lbl_estado_sim.config(text=f"Finalizado con código {dato}", bg="#FFF5F5", fg="#C53030")

        self.master.after(100, self._procesar_cola_logs)

    # Input  : linea (str) - Texto a insertar en el visor de consola
    # Output : None
    # Aplica resaltado de color según el prefijo del mensaje y desplaza el visor al final
    def _agregar_linea_consola(self, linea):
        tag = None
        if linea.startswith(("[stderr]", "[ERROR]")) or "Error" in linea or "Traceback" in linea:
            tag = "stderr"
        elif linea.startswith(("[Warning]", "[AVISO]")):
            tag = "warning"
        elif linea.startswith(">>>"):
            tag = "cmd"
        elif linea.startswith("[OK]"):
            tag = "ok"

        self.txt_consola.config(state=tk.NORMAL)
        if tag:
            self.txt_consola.insert(tk.END, linea, tag)
        else:
            self.txt_consola.insert(tk.END, linea)
        self.txt_consola.see(tk.END)
        self.txt_consola.config(state=tk.DISABLED)

    # Input  : ninguno
    # Output : None
    # Abre la carpeta datos_extraidos en el explorador de archivos del sistema operativo
    def _abrir_carpeta_salida(self):
        ruta_salida = os.path.join(self.root_dir, 'datos_extraidos')
        if not os.path.isdir(ruta_salida):
            messagebox.showinfo("Aviso", "La carpeta datos_extraidos aún no existe.")
            return
        if sys.platform.startswith('win'):
            os.startfile(ruta_salida)
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', ruta_salida])
        else:
            subprocess.Popen(['xdg-open', ruta_salida])


if __name__ == "__main__":
    # Detecta automáticamente la carpeta raíz donde reside main.py
    dir_actual = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isfile(os.path.join(dir_actual, 'main.py')) and os.path.isfile(os.path.join(dir_actual, '..', 'main.py')):
        dir_actual = os.path.abspath(os.path.join(dir_actual, '..'))

    raiz = tk.Tk()
    app = EmergencyEarthquakeApp(raiz, dir_actual)
    raiz.mainloop()