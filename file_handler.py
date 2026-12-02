# Grupo 7
# Modulo de manejo de archivos, estructuras de datos y geocodificacion

from collections import defaultdict
from datetime import datetime
from itertools import chain
from pathlib import Path
import os
import re
import shutil
import ssl
import urllib.request

import certifi
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
import numpy as np
import pandas as pd

# Certificado SSL para solicitudes a Nominatim
ssl_context = ssl.create_default_context(cafile=certifi.where())
urllib.request.install_opener(
    urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context))
)

# Constantes
DATA_FOLDER = os.environ.get('QUAKE_DATA_FOLDER', 'datos')
OUTPUT_FOLDER = os.environ.get('QUAKE_OUTPUT_FOLDER', 'datos_extraidos')

# Extensiones que forman parte de los datos de entrada
DATA_EXTENSIONS = {'.csv', '.png'}

# Prefijos de archivos de estaciones que deben conservarse en datos_extraidos.
# Se incluyen todos los proveedores (USGS, AFAD, INGV, CSN, ...) y no solo
# Stations_Unique.csv, porque cada terremoto puede depender de un archivo distinto.
STATION_FILE_PREFIXES = ('stations_', 'recording_stations', 'stationlist')

# Permite desactivar las consultas a Nominatim (util para pruebas sin conexion).
GEOCODE_ENABLED = os.environ.get('QUAKE_GEOCODE', '1').lower() not in {
    '0', 'false', 'no', 'off',
}

# Localidades especificas de la isla Awaji para desambiguacion en el evento de Kobe
AWAJI_TOWNS = {'Seidan', 'Tsuna', 'Higashiura', 'Hokudan', 'Ichinomiya', 'Sumoto', 'Awaji'}


# Utilidades de entrada / salida

# Input  : source (Path), destination (Path)
# Output : True si se copio el archivo - False si fallo
# Copia un archivo sin abortar el proceso completo si uno falla
def safe_copy(source, destination):
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return True
    except (OSError, shutil.Error) as exc:
        print(f'[Warning] Could not copy {source} -> {destination}: {exc}')
        return False


# Input  : path (Path)
# Output : DataFrame
# Lee un CSV tolerando codificaciones, archivos vacios y lineas mal formadas
def read_csv_safe(path):
    attempts = (
        {},
        {'encoding': 'utf-8-sig'},
        {'encoding': 'latin-1'},
        {'on_bad_lines': 'skip'},
    )
    last_error = None
    for extra in attempts:
        try:
            return pd.read_csv(path, low_memory=False, **extra)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
        except UnicodeDecodeError as exc:
            last_error = exc
        except (pd.errors.ParserError, ValueError) as exc:
            last_error = exc
        except OSError as exc:
            last_error = exc
            break

    print(f'[Warning] Could not read {path}: {last_error}')
    return pd.DataFrame()


# Input  : event_path (Path) -> carpeta del terremoto
# Output : dict con las claves/valores de earthquake_information.csv
def read_event_info(event_path):
    info_path = Path(event_path) / 'earthquake_information.csv'
    if not info_path.exists():
        return {}

    try:
        df = pd.read_csv(info_path)
    except Exception:
        return {}

    if df.empty or df.shape[1] < 2:
        return {}

    return {
        str(row.iloc[0]).strip(): row.iloc[1]
        for _, row in df.iterrows()
    }


# Input  : event_path (Path) -> carpeta del terremoto
# Output : (lat, lon) del epicentro - (nan, nan) si no esta disponible
def get_event_coordinates(event_path):
    info = read_event_info(event_path)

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

    lat = lookup(('Latitude (decimal degrees)', 'Latitude', 'LATITUDE', 'lat'))
    lon = lookup(('Longitude (decimal degrees)', 'Longitude', 'LONGITUDE', 'lon'))
    return lat, lon


# Clases

# Clase que almacena la informacion de un terremoto -> nombre / fecha / magnitud / ruta
class EarthquakeItem:
    def __init__(self, name, date, mag, path):
        self.name = name
        self.date = date
        self.magnitude = mag
        self.path = path
        self.folder_name = Path(path).name

    def __str__(self):
        return f'({self.name},{self.date},{self.magnitude},{self.path})'

    def __repr__(self):
        return f'({self.name},{self.date},{self.magnitude},{self.path})'

    # Input  : None
    # Output : count (int) - Cantidad de archivos .csv y .png filtrados y copiados
    def filter_data(self) -> int:
        destination_dir = self.path / '5_extracted_data'
        destination_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        for filepath in self.path.rglob('*'):
            if not filepath.is_file() or filepath.suffix.lower() not in DATA_EXTENSIONS:
                continue

            relative_path = filepath.relative_to(self.path)
            # Evita copiar 5_extracted_data dentro de si mismo y tambien las
            # copias internas que pudieran existir en eventos anidados.
            if '5_extracted_data' in relative_path.parts:
                continue

            target_path = destination_dir / relative_path
            if safe_copy(filepath, target_path):
                count += 1

        return count


# Funciones auxiliares

# Input  : fecha (string) -> 20260211
# Output : datetime si la fecha esta en el formato correcto - None si no lo esta
def parse_date(date):
    try:
        return datetime.strptime(str(date).strip(), '%Y%m%d')
    except (ValueError, TypeError):
        return None


# Input  : folder_name (string) -> '20110311_M9.1_Tohoku' / '19810000_Sequence_GulfOfCorinth'
# Output : (date, magnitude, name) - None si el nombre no se puede interpretar
# Interpreta nombres de carpeta con formatos ligeramente distintos:
#   fecha_magnitud_nombre, secuencias (AAAA0000_Sequence_nombre) y rangos (20162017_...)
def parse_event_folder(folder_name):
    parts = str(folder_name).split('_')
    if not parts or not parts[0].strip():
        return None

    raw_date = parts[0].strip()
    magnitude = parts[1].strip() if len(parts) > 1 else 'NA'
    event_name = '_'.join(parts[2:]).strip() if len(parts) > 2 else ''

    dt = parse_date(raw_date)

    # Secuencias o fechas incompletas: 19810000 -> 1981-01-01, 20162017 -> 2016-01-01
    if dt is None and re.fullmatch(r'\d{8}', raw_date):
        year = int(raw_date[:4])
        if 1000 <= year <= 3000:
            dt = datetime(year, 1, 1)

    if dt is None and re.fullmatch(r'\d{4}', raw_date):
        dt = datetime(int(raw_date), 1, 1)

    if dt is None:
        return None

    if not event_name:
        event_name = magnitude if magnitude and magnitude != 'NA' else raw_date

    return dt.date(), magnitude, event_name


# Input  : place (string) -> 'Adapazari  5- suburbs' / 'Izmit South  East *' / 'Aiyion city'
# Output : variants (list)
# Retorna una lista de nombres limpios ordenados de mayor a menor especificidad
def clean_place_variants(place):
    raw = str(place).replace('*', ' ').replace('_', ' ')
    raw = re.sub(r'\s+', ' ', raw).strip()
    if not raw:
        return []

    variants = []

    def add_variant(text):
        cleaned = re.sub(r'\s+', ' ', text).strip(' -_,;.')
        if cleaned and cleaned not in variants:
            variants.append(cleaned)

    add_variant(raw)

    # Eliminar aclaraciones entre parentesis ('Van (city center)' -> 'Van')
    no_parens = re.sub(r'\([^)]*\)', '', raw)
    add_variant(no_parens)

    # Eliminar sufijos administrativos ('Aiyion city' -> 'Aiyion')
    no_suffix = re.sub(
        r'\b(city|municipality|prefecture|province|district|town|village|county|region)\b',
        '',
        no_parens,
        flags=re.IGNORECASE,
    )
    add_variant(no_suffix)

    # Eliminar descriptores de ubicacion ('Hillside Hereke' -> 'Hereke')
    no_prefix = re.sub(
        r'^(hillside\s+above|hillside|near|around|central|upper|lower)\s+',
        '',
        no_suffix,
        flags=re.IGNORECASE,
    )
    add_variant(no_prefix)

    # Cortar subzonas ('Adapazari 5- suburbs', 'Gölcük - Centre')
    before_numbered_zone = re.split(r'\s+\d+\s*-', no_prefix)[0]
    add_variant(before_numbered_zone)

    if '-' in no_prefix:
        parts = [p.strip() for p in no_prefix.split('-') if p.strip()]
        if parts:
            add_variant(parts[0])
            if len(parts) > 1:
                add_variant(parts[-1])

    # Eliminar puntos cardinales y sectores ('Izmit South East' -> 'Izmit')
    for base in list(variants):
        no_cardinal = re.sub(
            r'(\s+(north|south|east|west|northeast|northwest|southeast|southwest|centre|center|suburbs|outskirts))+$',
            '',
            base,
            flags=re.IGNORECASE,
        )
        add_variant(no_cardinal)

    return variants


# Input  : place (string), admin_1 (string), country (string), eq_name (string)
# Output : queries (list)
# Retorna una lista de consultas ordenadas de mayor a menor especificidad para Nominatim
def build_geocode_queries(place, admin_1, country, eq_name=''):
    country_clean = str(country).replace('_', ' ').strip()
    admin_clean = '' if (admin_1 is None or pd.isna(admin_1)) else str(admin_1).strip()
    eq_clean = str(eq_name).replace('_', ' ').strip()

    place_variants = clean_place_variants(place)
    candidates = []

    # Desambiguacion explicita para localidades de la isla Awaji en Kobe
    if eq_clean.lower() == 'kobe' and any(v in AWAJI_TOWNS for v in place_variants):
        base_awaji = next(v for v in place_variants if v in AWAJI_TOWNS)
        candidates.append(f'{base_awaji}, Awaji Island, Hyogo, {country_clean}')
        candidates.append(f'{base_awaji}, Hyogo, {country_clean}')

    # Variantes limpias ancladas a la region administrativa
    if admin_clean:
        for variant in place_variants:
            if admin_clean.lower() != variant.lower():
                candidates.append(f'{variant}, {admin_clean}, {country_clean}')

    # Variantes limpias a nivel pais
    for variant in place_variants:
        if variant.lower() == country_clean.lower():
            candidates.append(country_clean)
        else:
            candidates.append(f'{variant}, {country_clean}')

    # Respaldo regional si la localidad es una microzona o transliteracion no indexada
    if admin_clean:
        candidates.append(f'{admin_clean}, {country_clean}')
    elif eq_clean:
        candidates.append(f'{eq_clean}, {country_clean}')

    queries = []
    for q in candidates:
        if q not in queries:
            queries.append(q)
    return queries


# Input  : zone_str (string), admin_1 (string), country (string), eq_name (string), coord_lookup (diccionario)
# Output : Series [latitude, longitude] - Coordenada directa o centroide para zonas multiples
def get_zone_coords(zone_str, admin_1, country, eq_name, coord_lookup):
    if pd.isna(zone_str) or not str(zone_str).strip():
        return pd.Series([np.nan, np.nan])

    admin_val = None if (admin_1 is None or pd.isna(admin_1)) else str(admin_1).strip()
    places = [p.strip() for p in str(zone_str).split(',') if p.strip()]
    coords = []

    for p in places:
        key = (p, admin_val, country, eq_name)
        if key in coord_lookup and not np.isnan(coord_lookup[key][0]):
            coords.append(coord_lookup[key])

    if not coords:
        return pd.Series([np.nan, np.nan])

    lat = np.mean([c[0] for c in coords])
    lon = np.mean([c[1] for c in coords])
    return pd.Series([round(lat, 6), round(lon, 6)])


# Input  : impact_dir (Path)
# Output : list[list[Path]] - Grupos de archivos ordenados por prioridad
# Itera los archivos de impacto y los ordena por prioridad -> impact_buildings > impact_all
def filter_impact_groups(impact_dir):
    building_files = sorted(
        f for f in impact_dir.glob('Impact_Buildings*.csv')
        if not f.name.endswith('_normalizado.csv')
    )
    if building_files:
        return [building_files]

    all_files = sorted(
        f for f in impact_dir.glob('Impact_All*.csv')
        if not f.name.endswith('_normalizado.csv')
    )
    if not all_files:
        return []

    buckets = {'ID_2': [], 'ID_1': [], 'ID_0': [], 'OTHER': []}
    for f in all_files:
        upper_name = f.stem.upper()
        if 'ID_2' in upper_name:
            buckets['ID_2'].append(f)
        elif 'ID_1' in upper_name:
            buckets['ID_1'].append(f)
        elif 'ID_0' in upper_name:
            buckets['ID_0'].append(f)
        else:
            buckets['OTHER'].append(f)

    return [buckets[k] for k in ('ID_2', 'ID_1', 'ID_0', 'OTHER') if buckets[k]]


# Manejo de datos y archivos

# Carpetas estandar dentro de un evento; no son eventos anidados
EVENT_SUBDIRS = {
    '1_Impact',
    '2_Rupture',
    '3_Recording_Stations',
    '4_OpenQuake_gmfs',
    '5_extracted_data',
}


# Input  : event_folder (Path) -> carpeta de un evento o de una secuencia
# Output : list[EarthquakeItem] -> evento(s) contenidos en la carpeta
# Las secuencias (p.ej. 20162017_Sequence_CentralItaly) contienen a su vez los
# terremotos individuales. Se agregan tanto la secuencia como sus eventos
# internos para no perder datos cuando solo los hijos tienen impacto/estaciones.
def build_event_items(event_folder):
    items = []

    parsed = parse_event_folder(event_folder.name)
    if parsed is None:
        print(
            f'[Warning] Skipping folder with unrecognized name: '
            f'{event_folder.name}'
        )
        return items

    date, magnitude, name = parsed
    items.append(EarthquakeItem(name, date, magnitude, event_folder))

    if 'sequence' not in event_folder.name.lower():
        return items

    for subfolder in sorted(event_folder.iterdir()):
        if not subfolder.is_dir() or subfolder.name in EVENT_SUBDIRS:
            continue
        nested = parse_event_folder(subfolder.name)
        if nested is None:
            continue
        nested_date, nested_magnitude, nested_name = nested
        items.append(
            EarthquakeItem(
                nested_name,
                nested_date,
                nested_magnitude,
                subfolder,
            )
        )

    return items


# Input  : path (Path) -> DATA_FOLDER/East_Asia/, earthquakes_dict (diccionario)
# Output : None (puebla el diccionario recibido)
# Carga los datos de cada terremoto al diccionario de actividad sismica
def data_to_dic(path, earthquakes_dict):
    for folder in path.iterdir():
        if folder.is_dir():
            country = folder.name
            temp_list = []

            for subfolder in sorted(folder.iterdir()):
                if subfolder.is_dir():
                    temp_list.extend(build_event_items(subfolder))

            earthquakes_dict[country] = temp_list


# Input  : event_dir (Path) -> carpeta de un evento o secuencia
# Output : Path | None -> carpeta 3_Recording_Stations de un evento anidado
# Las secuencias (p.ej. 20162017_Sequence_CentralItaly) guardan las estaciones en
# sus eventos internos y no en la carpeta de la secuencia. Se usa una de esas
# carpetas como respaldo para que el evento de secuencia tambien tenga estaciones.
def find_nested_station_dir(event_dir):
    try:
        subdirs = sorted(p for p in event_dir.iterdir() if p.is_dir())
    except OSError:
        return None

    for subdir in subdirs:
        if subdir.name in EVENT_SUBDIRS:
            continue
        if parse_event_folder(subdir.name) is None:
            continue
        for candidate in (
            subdir / '3_Recording_Stations',
            subdir / '5_extracted_data' / '3_Recording_Stations',
        ):
            if candidate.exists() and any(candidate.glob('*.csv')):
                return candidate
    return None


# Input  : earthquakes_dict (diccionario)
# Output : total_copied (int) -> Cantidad de archivos copiados a datos_extraidos
# Extrae los datos necesarios y los consolida en un directorio 'datos_extraidos'
def consolidate_data(earthquakes_dict):
    output_root = Path(OUTPUT_FOLDER)
    output_root.mkdir(parents=True, exist_ok=True)

    total_copied = 0

    def copy_matching(files, target_dir, predicate):
        nonlocal total_copied
        target_dir.mkdir(parents=True, exist_ok=True)
        for filepath in files:
            if filepath.is_file() and predicate(filepath.name):
                if safe_copy(filepath, target_dir / filepath.name):
                    total_copied += 1

    for country, eq_list in earthquakes_dict.items():
        # Algunos paises repiten el nombre del evento (Iceland, Haiti, Oaxaca).
        # Se desambigua solo cuando hay colision para no romper el resto de carpetas.
        name_counts = defaultdict(int)
        for eq in eq_list:
            # Windows no distingue mayusculas/minusculas en las rutas
            name_counts[eq.name.casefold()] += 1

        used_names = set()

        for eq in eq_list:
            original_path = eq.path
            extracted_dir = original_path / '5_extracted_data'
            # Se prefieren los datos originales porque son la fuente de verdad y
            # evitan depender de un 5_extracted_data incompleto o desactualizado.
            # Solo se usa la copia si el evento no tiene datos estandar en origen.
            original_has_data = any(
                (original_path / name).exists()
                for name in ('1_Impact', '3_Recording_Stations', '4_OpenQuake_gmfs')
            )
            if original_has_data:
                source_dir = original_path
            else:
                source_dir = extracted_dir if extracted_dir.exists() else original_path

            if name_counts[eq.name.casefold()] > 1:
                date_part = eq.date.strftime('%Y%m%d') if eq.date else 'unknown'
                folder_name = f'{eq.name}_{date_part}'
            else:
                folder_name = eq.name

            # Evita cualquier colision residual (sin distinguir mayusculas)
            base_name = folder_name
            suffix = 2
            while folder_name.casefold() in used_names:
                folder_name = f'{base_name}_{suffix}'
                suffix += 1
            used_names.add(folder_name.casefold())

            target_dir = output_root / country / folder_name
            target_dir.mkdir(parents=True, exist_ok=True)

            impact_target = target_dir / '1_Impact'
            station_target = target_dir / '3_Recording_Stations'
            gmf_target = target_dir / '4_OpenQuake_gmfs'
            sensitivity_target = gmf_target / 'Sensitivity'
            for target_data_dir in (
                impact_target,
                station_target,
                gmf_target,
                sensitivity_target,
            ):
                target_data_dir.mkdir(parents=True, exist_ok=True)

            impact_dir = source_dir / '1_Impact'
            station_dir = source_dir / '3_Recording_Stations'
            gmf_dir = source_dir / '4_OpenQuake_gmfs'

            # Impact -> daño a estructuras
            if impact_dir.exists():
                copy_matching(
                    impact_dir.glob('*.csv'),
                    impact_target,
                    lambda name: name.startswith(('Impact_Buildings', 'Impact_All')),
                )

            # Recording -> estaciones de medicion.
            # Se copian todos los proveedores (USGS, AFAD, INGV, CSN, ...) para que
            # risk_score siempre disponga de un archivo de estaciones utilizable.
            station_dirs = []
            if station_dir.exists():
                station_dirs.append(station_dir)
            # Secuencias: las estaciones estan en los eventos internos
            if not any(station_dir.glob('*.csv')):
                nested_station_dir = find_nested_station_dir(source_dir)
                if nested_station_dir is not None:
                    station_dirs.append(nested_station_dir)

            for source_station_dir in station_dirs:
                copy_matching(
                    chain(
                        source_station_dir.glob('*.csv'),
                        source_station_dir.glob('*.png'),
                    ),
                    station_target,
                    lambda name: name.lower().startswith(STATION_FILE_PREFIXES),
                )

            # GMFs
            if gmf_dir.exists():
                copy_matching(
                    chain(gmf_dir.glob('*.csv'), gmf_dir.glob('*.png')),
                    gmf_target,
                    lambda name: name.startswith(('site_model', 'median_gmf')),
                )

                # GMFs sensitivity
                sensitivity_dir = gmf_dir / 'Sensitivity'
                if sensitivity_dir.exists():
                    copy_matching(
                        sensitivity_dir.glob('*.csv'),
                        sensitivity_target,
                        lambda name: name.startswith(('gmf_median', 'calculation_summary')),
                    )

            summary_file = source_dir / 'earthquake_information.csv'
            if not summary_file.exists():
                summary_file = original_path / 'earthquake_information.csv'
            if summary_file.exists():
                safe_copy(summary_file, target_dir / 'earthquake_information.csv')

            eq.path = target_dir

    return total_copied


# Input  : df (DataFrame), evento (string) -> df_raw, 'M6.9_Kobe'
# Output : DataFrame
# Crea un DataFrame normalizado con las columnas generales de impacto.
# Acepta distintos esquemas (DS*, G*, D*, columnas agregadas, etc.) y conserva
# las coordenadas directas del CSV cuando existen.
def map_to_dataframe(df, evento):
    out = pd.DataFrame(index=df.index)
    out['EVENTO'] = evento

    col_map = defaultdict(list)
    for c in df.columns:
        col_map[str(c).strip().upper()].append(c)

    def get_col(candidates):
        for cand in candidates:
            if cand in col_map:
                return col_map[cand][0]
        return None

    used_columns = set()

    def sum_cols(candidates):
        # Suma columnas numericas evitando contar dos veces la misma columna.
        total = pd.Series(0.0, index=df.index)
        matched = []
        for cand in candidates:
            for orig in col_map.get(cand, []):
                if orig in used_columns:
                    continue
                used_columns.add(orig)
                total = total + pd.to_numeric(df[orig], errors='coerce').fillna(0.0)
                matched.append(orig)
        return total, matched

    c_name2 = get_col(['NAME_2', 'ADM2_NAME', 'MUNICIPALITY', 'DISTRICT', 'CITY'])
    c_name1 = get_col(['NAME_1', 'ADM1_NAME', 'PROVINCE', 'STATE', 'PREFECTURE', 'REGION'])
    c_name0 = get_col(['NAME_0', 'ADM0_NAME', 'COUNTRY'])

    if c_name2 and c_name1:
        ubic = df[c_name2].fillna(df[c_name1])
    elif c_name2:
        ubic = df[c_name2]
    elif c_name1:
        ubic = df[c_name1]
    else:
        ubic = pd.Series(pd.NA, index=df.index)

    if c_name0:
        ubic = ubic.fillna(df[c_name0])

    out['UBICACION_ZONA'] = ubic
    out['REGION_ADMIN'] = (
        df[c_name1] if c_name1 else pd.Series(pd.NA, index=df.index)
    )

    c_tax = get_col(['TAXONOMY', 'STRUCTURE_TYPE', 'BUILDING_TYPE', 'UNIT_TYPES'])
    c_ref = get_col(['REFERENCE', 'SOURCE'])
    out['TAXONOMIA'] = (
        df[c_tax] if c_tax else pd.Series(pd.NA, index=df.index)
    )
    out['REFERENCIA'] = (
        df[c_ref] if c_ref else pd.Series(pd.NA, index=df.index)
    )

    # Coordenadas incluidas directamente en el CSV de impacto (si existen)
    c_lat = get_col(['LATITUDE', 'LAT', 'ST_LAT', 'STATION_LAT'])
    c_lon = get_col(['LONGITUDE', 'LON', 'LONG', 'LNG', 'ST_LON', 'STATION_LON'])
    if c_lat:
        lat_direct = pd.to_numeric(df[c_lat], errors='coerce')
        out['_LAT_DIRECTA'] = lat_direct.where(lat_direct.between(-90, 90))
    else:
        out['_LAT_DIRECTA'] = np.nan
    if c_lon:
        lon_direct = pd.to_numeric(df[c_lon], errors='coerce')
        out['_LON_DIRECTA'] = lon_direct.where(lon_direct.between(-180, 180))
    else:
        out['_LON_DIRECTA'] = np.nan

    has_minor = any(k in col_map for k in ('MINOR', 'MINOR.1'))

    safe_candidates = [
        'SAFE', 'NONE', 'NO_DAMAGE', 'NO DAMAGE', 'NO DAMAGED UNITS',
        'UNDAMAGED', 'UNDAMAGED_UNITS', 'INTACT', 'NO_DAMAGED_UNITS',
        'GREEN', 'TAG_GREEN', 'HABITABLE', 'OCCUPIABLE',
        'D0', 'D0_NO_DAMAGE', 'DS0', 'DS0_NO_DAMAGE',
        'G0', 'G0_NO_DAMAGE', 'GRADE 0', 'GRADE 1',
        'D0 + D1', 'D0+D1',
    ]
    minor_candidates = [
        'MINOR', 'MINOR.1', 'MINOR_DAMAGE', 'MINOR_DAMAGED',
        'LIGHT', 'LIGHT_DAMAGE', 'LIGHTLY_DAMAGED', 'LOW',
        'AFFECTED_UNITS', 'AFFECTED UNITS',
        'D1', 'D1_NEGLIGIBLE_TO_SLIGHT_DAMAGE', 'D1_SLIGHT_DAMAGE',
        'DS1', 'DS1_SLIGHT', 'DS1_SLIGHT_DAMAGE',
        'G1', 'G1_SLIGHT_DAMAGE', 'GRADE 2',
        'SLIGHT', 'SLIGHT_DAMAGE', 'SLIGHTLY_DAMAGED',
        'UNDER_30%', 'UNDER 30%', 'PARTIAL_DAMAGE',
    ]

    if has_minor:
        safe_candidates.append('SLIGHT')
    else:
        minor_candidates.append('SLIGHT')

    s_unknown, m_unk = sum_cols([
        'UNKNOWN', 'X', '?', 'UNCLASSIFIED', 'NOT_SPECIFIED', 'NOT SPECIFIED',
        'NO_DATA', 'NO DATA', 'NO_ASSESED', 'NOT_ASSESSED',
    ])
    s_safe, m_safe = sum_cols(safe_candidates)
    s_minor, m_min = sum_cols(minor_candidates)
    s_moderate, m_mod = sum_cols([
        'MODERATE', 'MIDDLE', 'DAMAGED', 'DAMAGED_UNITS', 'DAMAGED UNITS',
        'DAMAGED_OR_DESTROYED', 'DAMAGED_OR_DESTROYED_UNITS', 'MEDIUM',
        'YELLOW', 'TAG_YELLOW', 'RESTRICTED',
        'D2', 'D2_MODERATE_DAMAGE', 'DS2', 'DS2_MODERATE',
        'DS2_MODARATE', 'DS2_MODARATE_DAMAGE', 'DS2_MODARATE_DAMAGED',
        'DS2_MODERATE_DAMAGE', 'G2', 'G2_MODERATE_DAMAGE', 'GRADE 3',
        'MODERATE_DAMAGE', 'MODERATELY_DAMAGED',
    ])
    s_severe, m_sev = sum_cols([
        'SEVERE', 'SEVERE.1', 'SEVERE_DAMAGE', 'EXTENSIVE', 'HEAVY',
        'HEAVY_DAMAGE', 'MAJOR', 'SERIOUS', 'SERIOUSLY_DAMAGED',
        'UNINHABITABLE', 'ORANGE', 'TAG_ORANGE',
        'D3', 'D3_HEAVY_DAMAGE', 'D3_SUBSTANTIAL_TO_HEAVY_DAMAGE',
        'DS3', 'DS3_EXTENSIVE', 'DS3_COMPLETE',
        'G3', 'G3_EXTREME_DAMAGE', 'GRADE 4',
        'OVER_30%', 'OVER 30%', 'SEVERELY_DAMAGED',
        'BUILDINGS_DAMAGED_ABOVE60%',
    ])
    s_collapse, m_col = sum_cols([
        'COLLAPSE', 'COLLAPSE.1', 'COLLAPSED', 'COLLAPSED_UNITS',
        'COLLAPSED UNITS', 'COLLAPSED_OR_PARTIALLY_COLLAPSED',
        'COMPLETE', 'DESTROYED', 'DESTROYED_UNITS', 'DESTROYED_OR_DAMAGED_BEYOND_REPAIR',
        'COMPLETE_DESTRUCTION_OR_MISSING', 'FATAL', 'TOTAL_COLLAPSE',
        'RED', 'TAG_RED', 'D4', 'D5', 'D4 + D5', 'D4+D5',
        'DS4', 'DS4_COMPLETE', 'DS5', 'DS5_COLLAPSE', 'DS5_COLLAPSED',
        'G4', 'G4_COMPLETE_DAMAGE', 'G5', 'GRADE 5',
    ])

    matched_all = list(dict.fromkeys(m_unk + m_safe + m_min + m_mod + m_sev + m_col))

    out['UNKNOWN'] = s_unknown
    out['SAFE_BASE'] = s_safe
    out['MINOR'] = s_minor
    out['MODERATE'] = s_moderate
    out['SEVERE'] = s_severe
    out['COLLAPSE'] = s_collapse

    if matched_all:
        active_matrix = df[matched_all].notna()
        out['ESQUEMA_DETECTADO'] = [
            '_'.join(col for col, active in zip(matched_all, row) if active) or 'OTRO'
            for row in active_matrix.to_numpy()
        ]
    else:
        out['ESQUEMA_DETECTADO'] = 'OTRO'

    cols_num = ['UNKNOWN', 'SAFE_BASE', 'MINOR', 'MODERATE', 'SEVERE', 'COLLAPSE']
    has_direct_coords = out['_LAT_DIRECTA'].notna() & out['_LON_DIRECTA'].notna()
    valid_mask = (out[cols_num].sum(axis=1) > 0) & (
        out['UBICACION_ZONA'].notna() | has_direct_coords
    )
    out = out[valid_mask].reset_index(drop=True)
    return out


# Input  : df (DataFrame), country (string), eq_name (string), geocode (RateLimiter),
#          coord_lookup (diccionario), fallback_coords (lat, lon) del epicentro
# Output : DataFrame con coordenadas
# Usa primero las coordenadas incluidas en el CSV, despues geocodifica y, si
# todo falla, rellena con las coordenadas del epicentro del evento.
def add_coordinates(
    df,
    country,
    eq_name,
    geocode,
    coord_lookup,
    fallback_coords=(np.nan, np.nan),
):
    if df.empty:
        df['latitude'] = pd.Series(dtype='float64')
        df['longitude'] = pd.Series(dtype='float64')
        return df.drop(
            columns=[c for c in ('_LAT_DIRECTA', '_LON_DIRECTA') if c in df.columns]
        )

    admin_series = (
        df['REGION_ADMIN']
        if 'REGION_ADMIN' in df.columns
        else pd.Series(pd.NA, index=df.index)
    )

    direct_lat = (
        pd.to_numeric(df['_LAT_DIRECTA'], errors='coerce')
        if '_LAT_DIRECTA' in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    direct_lon = (
        pd.to_numeric(df['_LON_DIRECTA'], errors='coerce')
        if '_LON_DIRECTA' in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    direct_valid = direct_lat.notna() & direct_lon.notna()

    unique_pairs = set()
    for pos, (zone_cell, admin_cell) in enumerate(
        zip(df['UBICACION_ZONA'], admin_series)
    ):
        if direct_valid.iloc[pos] or pd.isna(zone_cell):
            continue
        admin_val = None if pd.isna(admin_cell) else str(admin_cell).strip()
        for part in str(zone_cell).split(','):
            place_val = part.strip()
            if place_val:
                unique_pairs.add((place_val, admin_val))

    if geocode is not None:
        for place, admin_1 in sorted(unique_pairs, key=lambda x: (x[0], x[1] or '')):
            key = (place, admin_1, country, eq_name)
            if key in coord_lookup:
                continue

            queries = build_geocode_queries(place, admin_1, country, eq_name)
            location = None
            for q in queries:
                try:
                    location = geocode(q)
                except Exception as exc:
                    print(f"[Warning] Geocoding failed for '{q}': {exc}")
                    location = None
                if location:
                    break

            if (
                location
                and getattr(location, 'latitude', None) is not None
                and getattr(location, 'longitude', None) is not None
            ):
                coord_lookup[key] = (location.latitude, location.longitude)
            else:
                coord_lookup[key] = (np.nan, np.nan)
                reference = queries[0] if queries else place
                print(f"[Warning] Could not geocode '{place}' ({reference})")

    coords_df = pd.DataFrame({
        'zona': df['UBICACION_ZONA'],
        'admin': admin_series,
    })
    geocoded = coords_df.apply(
        lambda row: get_zone_coords(
            row['zona'], row['admin'], country, eq_name, coord_lookup
        ),
        axis=1,
    )

    if geocoded.empty:
        geo_lat = pd.Series(np.nan, index=df.index)
        geo_lon = pd.Series(np.nan, index=df.index)
    else:
        geo_lat = geocoded.iloc[:, 0]
        geo_lon = geocoded.iloc[:, 1]

    lat = direct_lat.where(direct_valid, geo_lat)
    lon = direct_lon.where(direct_valid, geo_lon)

    fb_lat, fb_lon = fallback_coords
    if pd.notna(fb_lat) and pd.notna(fb_lon):
        lat = lat.fillna(float(fb_lat))
        lon = lon.fillna(float(fb_lon))

    df['latitude'] = lat
    df['longitude'] = lon
    return df.drop(
        columns=[c for c in ('_LAT_DIRECTA', '_LON_DIRECTA') if c in df.columns]
    )


# Input  : earthquakes_dict (diccionario)
# Output : total_processed (int) - Cantidad de elementos procesados
# Normaliza los CSV de impacto y agrega las cordenadas de geolocalizacion
def process_impact_data(earthquakes_dict):
    output_root = Path(OUTPUT_FOLDER)

    geocode = None
    if GEOCODE_ENABLED:
        geolocator = Nominatim(
            user_agent='earthquake_impact_geocoder_grupo7',
            timeout=10
        )
        geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.1)

    coord_lookup = {}
    all_processed = []
    total_processed = 0

    for country, eq_list in earthquakes_dict.items():
        for eq in eq_list:
            impact_dir = eq.path / '1_Impact'
            if not impact_dir.exists():
                print(f'[Warning] No 1_Impact folder for {country} - {eq.name}')
                continue

            evento = f'{eq.magnitude}_{eq.name}'
            fallback_coords = get_event_coordinates(eq.path)
            eq_processed = []

            for file_group in filter_impact_groups(impact_dir):
                for filepath in file_group:
                    try:
                        df_raw = read_csv_safe(filepath)
                        if df_raw.empty:
                            print(f'[Warning] Empty or unreadable file: {filepath.name}')
                            continue

                        df_norm = map_to_dataframe(df_raw, evento)
                        if df_norm.empty:
                            print(
                                f'[Warning] No damage rows found in '
                                f'{country} - {eq.name} / {filepath.name}'
                            )
                            continue

                        df_enriched = add_coordinates(
                            df_norm,
                            country,
                            eq.name,
                            geocode,
                            coord_lookup,
                            fallback_coords=fallback_coords,
                        )

                        eq_processed.append(df_enriched)
                        all_processed.append(df_enriched)
                        total_processed += 1
                    except Exception as exc:
                        print(
                            f'[Warning] Could not process {filepath} '
                            f'({country} - {eq.name}): {exc}'
                        )

                if eq_processed:
                    break

            if eq_processed:
                try:
                    df_eq_consolidated = pd.concat(eq_processed, ignore_index=True)
                    eq_consolidated_path = (
                        eq.path / f'impacto_consolidado_{eq.name}.csv'
                    )
                    df_eq_consolidated.to_csv(eq_consolidated_path, index=False)
                except Exception as exc:
                    print(
                        f'[Warning] Could not write consolidated file for '
                        f'{country} - {eq.name}: {exc}'
                    )
            else:
                print(f'[Warning] No consolidated impact data for {country} - {eq.name}')

            print(f'{eq.name} finished')

    if all_processed:
        try:
            df_global = pd.concat(all_processed, ignore_index=True)
            df_global.to_csv(
                output_root / 'impacto_consolidado_normalizado.csv',
                index=False,
            )
        except Exception as exc:
            print(f'[Warning] Could not write global consolidated file: {exc}')

    return total_processed