import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from app import load_data

CITY_COLORS = {"Madrid": "#d62728", "Londres": "#1f77b4"}
CITY_FILL_COLORS = {
    "Madrid": "rgba(214, 39, 40, 0.18)",
    "Londres": "rgba(31, 119, 180, 0.18)",
}
MONTH_NAMES = [
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
]

MAX_TEMPERATURE = "metrics.temperature.max"
AVERAGE_TEMPERATURE = "metrics.temperature.avg"
MIN_TEMPERATURE = "metrics.temperature.min"
AVERAGE_RAIN = "metrics.precipitation.avg"


@st.cache_data(ttl=3600, show_spinner="Cargando datos meteorológicos...")
def get_dashboard_data() -> pd.DataFrame:
    return load_data()


def add_period(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["_period"] = pd.to_datetime(
        {"year": data["year"], "month": data["month"], "day": 1}
    )
    return data


def build_range_figure(data: pd.DataFrame) -> go.Figure:
    chart_data = add_period(data).sort_values("_period")
    figure = go.Figure()

    for city, color in CITY_COLORS.items():
        city_data = chart_data.loc[chart_data["city"] == city].sort_values("_period")
        if city_data.empty:
            continue

        # La banda se rellena entre las líneas mínima y máxima; la media queda encima.
        figure.add_trace(
            go.Scatter(
                x=city_data["_period"],
                y=city_data[MIN_TEMPERATURE],
                mode="lines",
                line={"width": 0, "color": color},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=city_data["_period"],
                y=city_data[MAX_TEMPERATURE],
                mode="lines",
                line={"width": 0, "color": color},
                fill="tonexty",
                fillcolor=CITY_FILL_COLORS[city],
                hovertemplate="Máxima: %{y:.1f} °C<extra></extra>",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=city_data["_period"],
                y=city_data[AVERAGE_TEMPERATURE],
                mode="lines",
                name=city,
                line={"color": color, "width": 2},
                hovertemplate="Media: %{y:.1f} °C<extra>%{fullData.name}</extra>",
            )
        )

    figure.update_layout(
        title="Evolución de la temperatura: rango mínimo-máximo y media",
        xaxis_title="Fecha",
        yaxis_title="Temperatura (°C)",
        xaxis={"tickformat": "%Y"},
        hovermode="x unified",
        template="plotly_white",
        legend_title="Ciudad",
    )
    return figure


def build_radar_figure(data: pd.DataFrame) -> go.Figure:
    monthly_profile = (
        data.groupby(["city", "month"])[[AVERAGE_TEMPERATURE, AVERAGE_RAIN]]
        .mean()
        .reset_index()
    )
    figure = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "polar"}, {"type": "polar"}]],
        subplot_titles=(
            "Temperatura media mensual (°C)",
            "Precipitación media mensual (mm)",
        ),
    )
    months = list(range(1, 13))
    month_labels = MONTH_NAMES + [MONTH_NAMES[0]]

    for city, color in CITY_COLORS.items():
        city_profile = (
            monthly_profile.loc[monthly_profile["city"] == city]
            .set_index("month")
            .reindex(months)
        )
        if city_profile.empty:
            continue

        for column, panel in (
            (AVERAGE_TEMPERATURE, 1),
            (AVERAGE_RAIN, 2),
        ):
            values = city_profile[column].tolist()
            values.append(values[0])
            figure.add_trace(
                go.Scatterpolar(
                    r=values,
                    theta=month_labels,
                    mode="lines",
                    name=city,
                    legendgroup=city,
                    showlegend=panel == 1,
                    line={"color": color, "width": 2},
                    fill="toself",
                    fillcolor=CITY_FILL_COLORS[city],
                    connectgaps=False,
                ),
                row=1,
                col=panel,
            )

    figure.update_layout(
        title="Perfil climático mensual medio",
        template="plotly_white",
        height=600,
        legend_title="Ciudad",
        polar={"angularaxis": {"direction": "clockwise"}},
        polar2={"angularaxis": {"direction": "clockwise"}},
    )
    return figure


def range_interpretation(data: pd.DataFrame) -> str:
    city_summary = data.groupby("city").agg(
        average_temperature=(AVERAGE_TEMPERATURE, "mean"),
        average_range=("thermal_range", "mean"),
    )
    warmer_city = city_summary["average_temperature"].idxmax()
    wider_range_city = city_summary["average_range"].idxmax()
    return (
        f"En el período mostrado, **{warmer_city}** tiene la mayor temperatura "
        f"media ({city_summary.loc[warmer_city, 'average_temperature']:.1f} °C). "
        f"**{wider_range_city}** presenta la mayor oscilación térmica media "
        f"({city_summary.loc[wider_range_city, 'average_range']:.1f} °C), es decir, "
        "una diferencia más amplia entre sus temperaturas máximas y mínimas."
    )


def radar_interpretation(data: pd.DataFrame) -> str:
    monthly_profile = data.groupby(["city", "month"]).agg(
        average_temperature=(AVERAGE_TEMPERATURE, "mean"),
        average_rain=(AVERAGE_RAIN, "mean"),
    )
    city_summary = monthly_profile.groupby("city").agg(
        average_temperature=("average_temperature", "mean"),
        estimated_annual_rain=("average_rain", "sum"),
    )
    warmer_city = city_summary["average_temperature"].idxmax()
    wetter_city = city_summary["estimated_annual_rain"].idxmax()
    return (
        f"El perfil mensual muestra que **{warmer_city}** tiene una temperatura "
        f"media más alta. Al sumar los promedios mensuales de precipitación, "
        f"**{wetter_city}** presenta la mayor estimación de lluvia anual. "
        "Los dos radares separan temperatura y precipitación para comparar sus "
        "estacionalidades sin mezclar escalas ni unidades."
    )


def render_summary(data: pd.DataFrame) -> None:
    st.subheader("Resumen instantáneo")
    latest = (
        add_period(data)
        .sort_values("_period")
        .groupby("city", sort=False)
        .tail(1)
        .set_index("city")
    )
    columns = st.columns(2)

    for column, city in zip(columns, CITY_COLORS):
        row = latest.loc[city]
        month = MONTH_NAMES[int(row["month"]) - 1]
        with column:
            st.markdown(f"#### {city}")
            st.caption(f"Último dato disponible: {month} de {int(row['year'])}")
            st.metric("Temperatura media", f"{row[AVERAGE_TEMPERATURE]:.1f} °C")
            st.metric("Precipitación media mensual", f"{row[AVERAGE_RAIN]:.1f} mm")


def main() -> None:
    st.set_page_config(page_title="Madrid y Londres | Meteometrics", layout="wide")
    st.title("Comparativa meteorológica: Madrid y Londres")
    st.caption("Datos históricos normalizados a °C y mm.")

    try:
        df_total = get_dashboard_data()
    except requests.exceptions.RequestException as error:
        st.error(f"No se pudieron cargar los datos meteorológicos: {error}")
        st.stop()

    if df_total.empty:
        st.warning("La API no devolvió datos meteorológicos.")
        return

    required_columns = {
        "city",
        "year",
        "month",
        MAX_TEMPERATURE,
        AVERAGE_TEMPERATURE,
        MIN_TEMPERATURE,
        AVERAGE_RAIN,
        "thermal_range",
    }
    missing_columns = required_columns.difference(df_total.columns)
    if missing_columns:
        st.error(f"Faltan columnas necesarias: {', '.join(sorted(missing_columns))}")
        st.stop()

    missing_cities = set(CITY_COLORS).difference(df_total["city"].unique())
    if missing_cities:
        st.error(f"Faltan datos para estas ciudades: {', '.join(sorted(missing_cities))}")
        st.stop()

    render_summary(df_total)

    st.subheader("Evolución de temperatura")
    st.plotly_chart(build_range_figure(df_total), use_container_width=True)
    st.markdown(range_interpretation(df_total))

    st.subheader("Perfil climático por mes")
    st.plotly_chart(build_radar_figure(df_total), use_container_width=True)
    st.markdown(radar_interpretation(df_total))


if __name__ == "__main__":
    main()
