# Grupo 7
# Formato de codigo :
# Datos manejados -> español
# Codigo -> Ingles
# Estructura manejada: root\{data_folder}\{region}\{country}\{earthquake}

from pathlib import Path

from file_handler import (
    DATA_FOLDER,
    OUTPUT_FOLDER,
    consolidate_data,
    data_to_dic,
    process_impact_data,
)

try:
    from risk_score import generar_todos as generar_risk_scores
except ImportError:  # Permite ejecutar main.py aunque risk_score.py no exista
    generar_risk_scores = None


# Diccionario de actividad sismica (aka. terremotos)
earthquakes = {}


def cargar_terremotos(folder):
    # Carga los terremotos por region/pais en el diccionario
    earthquakes.clear()
    for subfolder in sorted(folder.iterdir()):
        if subfolder.is_dir():
            try:
                data_to_dic(subfolder, earthquakes)
            except Exception as exc:
                print(f'[Warning] Could not load {subfolder}: {exc}')


def main():
    folder = Path(DATA_FOLDER)

    # Verificacion inicial -> DATA_FOLDER existe y es un directorio
    if not (folder.exists() and folder.is_dir()):
        print(f'[Error] Data folder not found: {folder}')
        return

    cargar_terremotos(folder)

    # Filtra los archivos .csv y .png por cada terremoto
    for country, eq_list in earthquakes.items():
        for earthquake in eq_list:
            try:
                earthquake.filter_data()
            except Exception as exc:
                print(f'[Warning] Could not filter {country} - {earthquake.name}: {exc}')

    total_events = sum(len(eq_list) for eq_list in earthquakes.values())
    print(f'Countries: {len(earthquakes)} | Earthquakes: {total_events}')

    try:
        consolidate_data(earthquakes)
    except Exception as exc:
        print(f'[Error] consolidate_data failed: {exc}')

    try:
        process_impact_data(earthquakes)
    except Exception as exc:
        print(f'[Error] process_impact_data failed: {exc}')

    # Genera risk_score_*.csv para cada evento con datos suficientes
    if generar_risk_scores is not None:
        try:
            output_dir = Path(OUTPUT_FOLDER)
            raiz_riesgo = output_dir if output_dir.exists() else Path(__file__).resolve().parent
            generar_risk_scores(raiz_riesgo)
        except Exception as exc:
            print(f'[Error] risk score generation failed: {exc}')
    else:
        print('[Warning] risk_score.py not found; risk scores were not generated')


if __name__ == '__main__':
    main()