import pandas as pd
import requests

url_mad = "https://meteometrics.rlopez.org/clean-historical-data/MAD"
url_lon = "https://meteometrics.rlopez.org/clean-historical-data/LON"


def convert_units(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    fahrenheit_rows = data["metrics.temperature.unit"].eq("F")
    temperature_columns = [
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ]
    # La fórmula vectorizada convierte solo las filas etiquetadas en Fahrenheit.
    if fahrenheit_rows.any():
        # El resultado puede tener decimales, así que las columnas deben admitir floats.
        data[temperature_columns] = data[temperature_columns].astype(float)
        data.loc[fahrenheit_rows, temperature_columns] = (
            data.loc[fahrenheit_rows, temperature_columns].sub(32).mul(5 / 9)
        )
        data.loc[fahrenheit_rows, "metrics.temperature.unit"] = "C"

    inches_rows = data["metrics.precipitation.unit"].eq("inches")
    # 1 pulgada equivale a 25,4 mm; las demás unidades no se modifican.
    if inches_rows.any():
        data["metrics.precipitation.avg"] = data[
            "metrics.precipitation.avg"
        ].astype(float)
        data.loc[inches_rows, "metrics.precipitation.avg"] = (
            data.loc[inches_rows, "metrics.precipitation.avg"].mul(25.4)
        )
        data.loc[inches_rows, "metrics.precipitation.unit"] = "mm"

    return data


def enrich_data(data: pd.DataFrame) -> pd.DataFrame:
    # El orden cronológico hace que la suma acumulada avance mes a mes.
    data = data.sort_values(["city", "year", "month"], kind="stable").copy()

    max_temperature = "metrics.temperature.max"
    average_temperature = "metrics.temperature.avg"
    min_temperature = "metrics.temperature.min"
    average_rain = "metrics.precipitation.avg"

    data["thermal_range"] = data[max_temperature] - data[min_temperature]
    data["cumulative_rain_year"] = data.groupby(
        ["city", "year"], sort=False
    )[average_rain].cumsum()
    data["kpi.heat_stress_index"] = data[max_temperature].div(data[average_rain])

    # El Z-score compara cada mes con la media y desviación histórica de su ciudad.
    temperature_by_city = data.groupby("city")[average_temperature]
    city_mean = temperature_by_city.transform("mean")
    city_std = temperature_by_city.transform("std")
    data["kpi.temp_zscore"] = (data[average_temperature] - city_mean).div(city_std)

    return data


def load_data() -> pd.DataFrame:
    # Realiza la petición para Madrid
    response = requests.get(url_mad)
    response.raise_for_status()
    raw_data_madrid = response.json()
    data_madrid = pd.json_normalize(raw_data_madrid)
    data_madrid["city"] = "Madrid"

    # Realiza la petición para Londres
    response = requests.get(url_lon)
    response.raise_for_status()
    raw_data_londres = response.json()
    data_londres = pd.json_normalize(raw_data_londres)
    data_londres["city"] = "Londres"

    df_total = pd.concat([data_madrid, data_londres], ignore_index=True)
    df_total = convert_units(df_total)
    df_total = enrich_data(df_total)
    return df_total


def main() -> None:
    try:
        print(load_data())
    except requests.exceptions.RequestException as error:
        print(f"Error en la petición: {error}")


if __name__ == "__main__":
    main()
