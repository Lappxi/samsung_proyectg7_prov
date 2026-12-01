# Grupo 7
# Formato de codigo :
# Datos manejados -> español
# Codigo -> Ingles

# Spanglish > English or Spanish

# Estructura manejada: root\{data_folder}\{country}\{earthquake}

# Librerias requeridas

# Externas al curso (segun yo :p)
from collections import defaultdict
from itertools import chain
import re
import shutil
# Para agregar las cordenadas de geolocalizacion
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
# Para las solicitudes a Nominatim desde el frontend
import ssl
import certifi
import urllib.request

# Explicadas en el curso
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import os

# Certificado
ssl_context = ssl.create_default_context(cafile=certifi.where())
urllib.request.install_opener(
    urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context))
)

# Constantes

# Nombre de la carpeta donde se almacenan los datos (con respecto al directorio donde esta este archivo)
DATA_FOLDER = os.environ.get('QUAKE_DATA_FOLDER', 'datos')
OUTPUT_FOLDER = os.environ.get('QUAKE_OUTPUT_FOLDER', 'datos_extraidos')

# Localidades especificas de la isla Awaji para desambiguacion en el evento de Kobe
AWAJI_TOWNS = {'Seidan', 'Tsuna', 'Higashiura', 'Hokudan', 'Ichinomiya', 'Sumoto', 'Awaji'}

# Clases

# Clase que almacena la informacion de un terremoto -> nombre / fecha / magnitud / ruta (Usado para realizar analisis individuales rapidamente)
class EarthquakeItem:
    def __init__(self, name, date, mag, path):
        self.name = name
        self.date = date
        self.magnitude = mag
        self.path = path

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
            if filepath.is_file() and filepath.suffix.lower() in {'.csv', '.png'}:
                if destination_dir in filepath.parents:
                    continue

                relative_path = filepath.relative_to(self.path)
                target_path = destination_dir / relative_path
                target_path.parent.mkdir(parents=True, exist_ok=True)

                shutil.copy2(filepath, target_path)
                count += 1

        return count

# Variables globales

# Diccionario de actividad sismica (aka. terremotos)
earthquakes = {}

# Funciones

# Auxiliares

# Input  : fecha (string) -> 20260211
# Output : datetime si la fecha esta en el formato correcto - None si no lo esta
def parse_date(date):
    try:
        return datetime.strptime(date, '%Y%m%d')
    except (ValueError, TypeError):
        return None
    
# Input  : place (string) -> 'Adapazari  5- suburbs' / 'Izmit South  East *' / 'Aiyion city'
# Output : variants (list)
# Retorna una lista de nombres limpios ordenados de mayor a menor especificidad
def clean_place_variants(place):
    raw = str(place).replace('*', ' ').replace('_', ' ')
    raw = re.sub(r'\s+', ' ', raw).strip()
    if not raw:
        return []

    variants = []

    # Input  : text (string)
    # Output : None (agrega variante limpia sin duplicados)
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
    # Datos para Kobe
    if eq_clean.lower() == 'kobe' and any(v in AWAJI_TOWNS for v in place_variants):
        base_awaji = next(v for v in place_variants if v in AWAJI_TOWNS)
        candidates.append(f'{base_awaji}, Awaji Island, Hyogo, {country_clean}')
        candidates.append(f'{base_awaji}, Hyogo, {country_clean}')

    # Variantes limpias ancladas a la region administrativa
    if admin_clean:
        for variant in place_variants:
            if admin_clean.lower() != variant.lower():
                candidates.append(f'{variant}, {admin_clean}, {country_clean}')

    # Variables limpias a nivel pais (evitando 'Egypt, Egypt' cuando UBICACION_ZONA proviene de NAME_0)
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
# Obtiene las cordenadas geograficas para las ubicaciones (geopy)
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

    # Si no existen archivos Impact_Buildings, usa Impact_All priorizando mayor granularidad (ID_2 > ID_1 > ID_0)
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
    
# Manejo de datos

# Input  : path (Path) -> DATA_FOLDER/East_Asia/
# Output : None (puebla el diccionario global earthquakes)
# Carga los datos de cada terremoto al diccionario global
def data_to_dic(path):
    for folder in path.iterdir():
        if folder.is_dir():
            country = folder.name
            temp_list = []

            for subfolder in folder.iterdir():
                if subfolder.is_dir():
                    data = subfolder.name.split('_')
                    if len(data) < 3:
                        continue
                    dt = parse_date(data[0])
                    if dt is None:
                        continue
                    temp_list.append(
                        EarthquakeItem(data[2], dt.date(), data[1], subfolder)
                    )

            earthquakes[country] = temp_list

# Input  : earthquakes_dict (diccionario)
# Output : total_copied (int) -> Cantidad de archivos copiados a datos_extraidos
# Extrae los datos necesarios y los consolida en un directorio 'datos_extraido'
def consolidate_data(earthquakes_dict):
    output_root = Path(OUTPUT_FOLDER)
    output_root.mkdir(parents=True, exist_ok=True)

    total_copied = 0

    for country, eq_list in earthquakes_dict.items():
        for eq in eq_list:
            source_dir = eq.path / '5_extracted_data'
            data_dirs = [
                source_dir / '1_Impact',
                source_dir / '3_Recording_Stations',
                source_dir / '4_OpenQuake_gmfs',
            ]

            if not source_dir.exists():
                print(f'[Warning] No 5_extracted_data folder found for {country} - {eq.name}')
                continue

            target_dir = output_root / country / eq.name
            eq.path = target_dir
            target_dir.mkdir(parents=True, exist_ok=True)

            target_data_dirs = [
                target_dir / '1_Impact',
                target_dir / '3_Recording_Stations',
                target_dir / '4_OpenQuake_gmfs',
                target_dir / '4_OpenQuake_gmfs' / 'Sensitivity',
            ]
            for target_data_dir in target_data_dirs:
                target_data_dir.mkdir(parents=True, exist_ok=True)

            # Impact -> daño a estructuras
            for filepath in data_dirs[0].glob('*.csv'):
                if filepath.name.startswith(('Impact_Buildings', 'Impact_All')):
                    shutil.copy2(filepath, target_data_dirs[0] / filepath.name)
                    total_copied += 1

            # Recording -> estaciones de medicion
            for filepath in chain(data_dirs[1].glob('*.csv'), data_dirs[1].glob('*.png')):
                if filepath.name.startswith(('Stations_Unique', 'recording_stations')):
                    shutil.copy2(filepath, target_data_dirs[1] / filepath.name)
                    total_copied += 1

            # GMFs
            for filepath in chain(data_dirs[2].glob('*.csv'), data_dirs[2].glob('*.png')):
                if filepath.name.startswith(('site_model', 'median_gmf')):
                    shutil.copy2(filepath, target_data_dirs[2] / filepath.name)
                    total_copied += 1

            # GMFs sensitivity
            sensitivity_folder = data_dirs[2] / 'Sensitivity'
            for filepath in sensitivity_folder.glob('*.csv'):
                if filepath.name.startswith(('gmf_median', 'calculation_summary')):
                    shutil.copy2(filepath, target_data_dirs[3] / filepath.name)
                    total_copied += 1

            summary_file = source_dir / 'earthquake_information.csv'
            if summary_file.exists():
                shutil.copy2(summary_file, target_dir)

    return total_copied

# Input  : df (DataFrame), evento (string) -> df_raw, 'M6.9_Kobe'
# Output : DataFrame
# Crea un DataFrame normalizado con las columnas generales de impacto
def map_to_dataframe(df, evento):
    out = pd.DataFrame(index=df.index)
    out['EVENTO'] = evento

    # Mapa auxiliar que conserva todas las columnas
    col_map = defaultdict(list)
    for c in df.columns:
        col_map[str(c).strip().upper()].append(c)

    # Input  : candidates (list[str])
    # Output : str | None
    # Retorna el nombre original de la primera columna coincidente
    def get_col(candidates):
        for cand in candidates:
            if cand in col_map:
                return col_map[cand][0]
        return None

    # Input  : candidates (list[str])
    # Output : tuple (Series, list[str])
    # Suma numerica y columnas originales detectadas
    def sum_cols(candidates):
        total = pd.Series(0.0, index=df.index)
        matched = []
        for cand in candidates:
            if cand in col_map:
                for orig in col_map[cand]:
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
    out['REGION_ADMIN'] = df[c_name1] if c_name1 else pd.NA

    c_tax = get_col(['TAXONOMY', 'STRUCTURE_TYPE', 'BUILDING_TYPE', 'UNIT_TYPES'])
    c_ref = get_col(['REFERENCE', 'SOURCE'])
    out['TAXONOMIA'] = df[c_tax] if c_tax else pd.NA
    out['REFERENCIA'] = df[c_ref] if c_ref else pd.NA

    # Si 'SLIGHT' coexiste con 'MINOR', representa el nivel base habitable (SAFE_BASE)
    has_minor = any(k in col_map for k in ('MINOR', 'MINOR.1'))
    safe_candidates = [
        'SAFE', 'NONE', 'NO_DAMAGE', 'NO DAMAGE', 'UNDAMAGED', 'INTACT',
        'GREEN', 'TAG_GREEN', 'HABITABLE', 'OCCUPIABLE',
        'D0', 'D1', 'D0 + D1', 'D0+D1', 'DS0', 'GRADE 0', 'GRADE 1', 'G0', 'G1',
    ]
    minor_candidates = [
        'MINOR', 'MINOR.1', 'LIGHT', 'LOW',
        'AFFECTED_UNITS', 'AFFECTED UNITS',
        'D2', 'DS1', 'GRADE 2', 'G2',
    ]

    if has_minor:
        safe_candidates.append('SLIGHT')
    else:
        minor_candidates.append('SLIGHT')

    # Grupos de columnas equivalentes por nivel de daño
    s_unknown, m_unk = sum_cols([
        'UNKNOWN', 'X', '?', 'UNCLASSIFIED', 'NOT_SPECIFIED', 'NOT SPECIFIED', 'NO_DATA', 'NO DATA'
    ])
    s_safe, m_safe = sum_cols(safe_candidates)
    s_minor, m_min = sum_cols(minor_candidates)
    s_moderate, m_mod = sum_cols([
        'MODERATE', 'MIDDLE', 'DAMAGED', 'DAMAGED_UNITS', 'DAMAGED UNITS', 'MEDIUM',
        'YELLOW', 'TAG_YELLOW', 'RESTRICTED',
        'D3', 'DS2', 'GRADE 3', 'G3',
    ])
    s_severe, m_sev = sum_cols([
        'SEVERE', 'SEVERE.1', 'EXTENSIVE', 'HEAVY', 'MAJOR', 'SERIOUS', 'UNINHABITABLE',
        'ORANGE', 'D4', 'DS3', 'GRADE 4', 'G4',
    ])
    s_collapse, m_col = sum_cols([
        'COLLAPSE', 'COLLAPSE.1', 'COLLAPSED', 'COLLAPSED_UNITS', 'COLLAPSED UNITS',
        'COMPLETE', 'DESTROYED', 'FATAL', 'TOTAL_COLLAPSE',
        'RED', 'TAG_RED', 'D5', 'D4 + D5', 'D4+D5', 'DS4', 'DS5', 'GRADE 5', 'G5',
    ])

    matched_all = list(dict.fromkeys(m_unk + m_safe + m_min + m_mod + m_sev + m_col))

    out['UNKNOWN'] = s_unknown
    out['SAFE_BASE'] = s_safe
    out['MINOR'] = s_minor
    out['MODERATE'] = s_moderate
    out['SEVERE'] = s_severe
    out['COLLAPSE'] = s_collapse

    # Deteccion de esquema por fila segun las columnas con valores no nulos en cada registro
    if matched_all:
        active_matrix = df[matched_all].notna()
        out['ESQUEMA_DETECTADO'] = [
            '_'.join(col for col, active in zip(matched_all, row) if active) or 'OTRO'
            for row in active_matrix.to_numpy()
        ]
    else:
        out['ESQUEMA_DETECTADO'] = 'OTRO'

    cols_num = ['UNKNOWN', 'SAFE_BASE', 'MINOR', 'MODERATE', 'SEVERE', 'COLLAPSE']
    valid_mask = (out[cols_num].sum(axis=1) > 0) & out['UBICACION_ZONA'].notna()
    out = out[valid_mask].reset_index(drop=True)
    return out

# Input  : df (DataFrame), country (string), eq_name (string), geocode (RateLimiter), coord_lookup (diccionario)
# Output : DataFrame con cordenadas
# Obtiene las cordenadas geograficas para cada ubicacion (de ser posible)
# En caso de no encontrar la cordenada, la libreria retorna un print de advertencia
def add_coordinates(df, country, eq_name, geocode, coord_lookup):
    if df.empty:
        df['latitude'] = pd.Series(dtype='float64')
        df['longitude'] = pd.Series(dtype='float64')
        return df

    admin_series = (
        df['REGION_ADMIN']
        if 'REGION_ADMIN' in df.columns
        else pd.Series(pd.NA, index=df.index)
    )

    unique_pairs = set()
    for zone_cell, admin_cell in zip(df['UBICACION_ZONA'], admin_series):
        if pd.isna(zone_cell):
            continue
        admin_val = None if pd.isna(admin_cell) else str(admin_cell).strip()
        for part in str(zone_cell).split(','):
            place_val = part.strip()
            if place_val:
                unique_pairs.add((place_val, admin_val))

    for place, admin_1 in sorted(unique_pairs, key=lambda x: (x[0], x[1] or '')):
        key = (place, admin_1, country, eq_name)
        if key not in coord_lookup:
            queries = build_geocode_queries(place, admin_1, country, eq_name)
            location = None
            for q in queries:
                location = geocode(q)
                if location:
                    break

            if location:
                coord_lookup[key] = (location.latitude, location.longitude)
            else:
                coord_lookup[key] = (np.nan, np.nan)
                print(f"[Warning] Could not geocode '{place}' ({queries[0]})")

    coords_df = pd.DataFrame({
        'zona': df['UBICACION_ZONA'],
        'admin': admin_series,
    })
    df[['latitude', 'longitude']] = coords_df.apply(
        lambda row: get_zone_coords(row['zona'], row['admin'], country, eq_name, coord_lookup),
        axis=1,
    )
    return df

# Input  : earthquakes_dict (diccionario)
# Output : total_processed (int) - Cantidad de elementos procesados
# Normaliza los CSV de impacto (Impact_Buildings o Impact_All como respaldo) y agrega las cordenadas de geolocalizacion
# Guarda una copia consolidada por terremoto y una copia global
def process_impact_data(earthquakes_dict):
    output_root = Path('datos_extraidos')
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
                continue

            evento = f'{eq.magnitude}_{eq.name}'
            eq_processed = []

            # Itera cada grupo de archivos de impacto
            # Obtiene los grupos con la funcion
            for file_group in filter_impact_groups(impact_dir):
                for filepath in file_group:
                    df_raw = pd.read_csv(filepath, low_memory=False)
                    df_norm = map_to_dataframe(df_raw, evento)
                    if df_norm.empty:
                        continue

                    df_enriched = add_coordinates(df_norm, country, eq.name, geocode, coord_lookup)

                    eq_processed.append(df_enriched)
                    all_processed.append(df_enriched)
                    total_processed += 1

                # Si este grupo ya fue procesado, no hace falta seguir procesando -> Impact_buildings > Impact_all
                if eq_processed:
                    break

            # Copia individual por terremoto
            if eq_processed:
                df_eq_consolidated = pd.concat(eq_processed, ignore_index=True)
                eq_consolidated_path = eq.path / f'impacto_consolidado_{eq.name}.csv'
                df_eq_consolidated.to_csv(eq_consolidated_path, index=False)

            print(f'{eq.name} finished')

    # Archivo global consolidado
    if all_processed:
        df_global = pd.concat(all_processed, ignore_index=True)
        df_global.to_csv(output_root / 'impacto_consolidado_normalizado.csv', index=False)

    return total_processed

# Main

if __name__ == '__main__':
    # Ruta del directorio de datos
    folder = Path(DATA_FOLDER)

    # Verificacion inicial -> DATA_FOLDER existe y es un directorio
    if folder.exists() and folder.is_dir():
        # Itera cada sub_directorio, esto siguiendo el formato 'DATA_FOLDER/region'
        # Verifica si es un directorio
        # Llama a la funcion de extraccion -> filtra los terremotos y obtiene solo los archivos csv & png
        for subfolder in folder.iterdir():
            if subfolder.is_dir():
                data_to_dic(folder / subfolder.name)

        # Itera cada pais dentro del diccionario de terremotos
        # Obtiene la lista de terremotos de ese pais (el item de la entrada)
        # Itera cada terremoto en la lista y filtra la data para cada uno
        for country in earthquakes:
            earthquake_list = earthquakes[country]    
            for earthquake in earthquake_list:      
                earthquake.filter_data()

        consolidate_data(earthquakes)
        process_impact_data(earthquakes)

        print(earthquakes)