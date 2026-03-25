import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import aiohttp
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(page_title="Temperature Analysis Dashboard", layout="wide")

SEASON_ORDER = ["winter", "spring", "summer", "autumn"]

def get_current_season():
    month = pd.Timestamp.now().month
    if month in [12, 1, 2]:
        return "winter"
    elif month in [3, 4, 5]:
        return "spring"
    elif month in [6, 7, 8]:
        return "summer"
    else:
        return "autumn"


@st.cache_data
def load_data(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    return df


def analyze_city(df_city: pd.DataFrame) -> pd.DataFrame:
    df_city = df_city.sort_values("timestamp").copy()

    df_city["rolling_mean_30"] = df_city["temperature"].rolling(window=30, min_periods=1).mean()
    df_city["rolling_std_30"] = df_city["temperature"].rolling(window=30, min_periods=1).std()
    df_city["rolling_std_30"] = df_city["rolling_std_30"].fillna(0)

    seasonal_stats = (
        df_city.groupby("season")["temperature"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "season_mean", "std": "season_std"})
    )

    df_city = df_city.merge(seasonal_stats, on="season", how="left")

    df_city["lower_bound"] = df_city["season_mean"] - 2 * df_city["season_std"]
    df_city["upper_bound"] = df_city["season_mean"] + 2 * df_city["season_std"]

    df_city["is_anomaly"] = (
        (df_city["temperature"] < df_city["lower_bound"]) |
        (df_city["temperature"] > df_city["upper_bound"])
    )

    return df_city


def analyze_all_cities_sequential(df: pd.DataFrame) -> pd.DataFrame:
    result = []
    for city in df["city"].unique():
        city_df = df[df["city"] == city]
        result.append(analyze_city(city_df))
    return pd.concat(result, ignore_index=True)


def analyze_all_cities_parallel(df: pd.DataFrame) -> pd.DataFrame:
    cities = df["city"].unique()

    with ThreadPoolExecutor() as executor:
        result = list(executor.map(
            lambda city: analyze_city(df[df["city"] == city]),
            cities
        ))

    return pd.concat(result, ignore_index=True)


def compute_season_profile(df_city: pd.DataFrame) -> pd.DataFrame:
    season_profile = (
        df_city.groupby("season")["temperature"]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )
    season_profile["season"] = pd.Categorical(
        season_profile["season"], categories=SEASON_ORDER, ordered=True
    )
    return season_profile.sort_values("season")


def get_city_season_norm(df_city: pd.DataFrame, season: str):
    stats = (
        df_city[df_city["season"] == season]["temperature"]
        .agg(["mean", "std"])
    )
    mean_temp = stats["mean"]
    std_temp = stats["std"]
    return mean_temp, std_temp


def get_current_temperature_sync(city: str, api_key: str):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }
    response = requests.get(url, params=params, timeout=10)

    if response.status_code != 200:
        return None, response.json()

    data = response.json()
    return data["main"]["temp"], data


async def get_current_temperature_async_single(session, city: str, api_key: str):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }
    async with session.get(url, params=params) as response:
        data = await response.json()
        if response.status != 200:
            return city, None, data
        return city, data["main"]["temp"], data


async def get_multiple_temperatures_async(cities, api_key):
    async with aiohttp.ClientSession() as session:
        tasks = [get_current_temperature_async_single(session, city, api_key) for city in cities]
        return await asyncio.gather(*tasks)


def benchmark_sync_vs_async(cities, api_key):
    sync_results = {}
    start_sync = time.perf_counter()
    for city in cities:
        temp, _ = get_current_temperature_sync(city, api_key)
        sync_results[city] = temp
    sync_time = time.perf_counter() - start_sync

    start_async = time.perf_counter()
    async_results_raw = asyncio.run(get_multiple_temperatures_async(cities, api_key))
    async_time = time.perf_counter() - start_async

    async_results = {city: temp for city, temp, _ in async_results_raw}

    return sync_results, sync_time, async_results, async_time


st.title("Анализ температур и мониторинг погоды")
st.markdown("""
Это приложение анализирует исторические температурные данные,
ищет аномалии и сравнивает текущую температуру через OpenWeatherMap API
с исторической нормой.
""")

uploaded_file = st.file_uploader("Загрузите файл temperature_data.csv", type=["csv"])

if uploaded_file is not None:
    df = load_data(uploaded_file)

    st.success("Файл успешно загружен!")

    with st.spinner("Проводим анализ данных..."):
        t1 = time.perf_counter()
        analyzed_seq = analyze_all_cities_sequential(df)
        seq_time = time.perf_counter() - t1

        t2 = time.perf_counter()
        analyzed_par = analyze_all_cities_parallel(df)
        par_time = time.perf_counter() - t2

    analyzed_df = analyzed_par.copy()

    st.subheader("Сравнение скорости анализа")
    col1, col2 = st.columns(2)
    col1.metric("Последовательный анализ", f"{seq_time:.4f} сек")
    col2.metric("Параллельный анализ", f"{par_time:.4f} сек")

    if par_time < seq_time:
        st.info("Параллельная обработка оказалась быстрее.")
    else:
        st.info("На этом объёме данных параллельность не дала ускорения или даже замедлила расчёты.")

    cities = sorted(analyzed_df["city"].unique())
    selected_city = st.selectbox("Выберите город", cities)

    city_df = analyzed_df[analyzed_df["city"] == selected_city].copy()
    city_df = city_df.sort_values("timestamp")

    st.subheader(f"Анализ для города: {selected_city}")

    st.markdown("## Описательная статистика")
    desc = city_df["temperature"].describe().to_frame().T
    st.dataframe(desc, use_container_width=True)

    st.markdown("## Временной ряд температуры")

    fig_ts = go.Figure()

    fig_ts.add_trace(go.Scatter(
        x=city_df["timestamp"],
        y=city_df["temperature"],
        mode="lines",
        name="Температура"
    ))

    fig_ts.add_trace(go.Scatter(
        x=city_df["timestamp"],
        y=city_df["rolling_mean_30"],
        mode="lines",
        name="Скользящее среднее (30 дней)"
    ))

    anomalies = city_df[city_df["is_anomaly"]]
    fig_ts.add_trace(go.Scatter(
        x=anomalies["timestamp"],
        y=anomalies["temperature"],
        mode="markers",
        name="Аномалии",
        marker=dict(size=7)
    ))

    fig_ts.update_layout(
        xaxis_title="Дата",
        yaxis_title="Температура (°C)",
        hovermode="x unified"
    )

    st.plotly_chart(fig_ts, use_container_width=True)

    st.markdown("## Сезонный профиль")

    season_profile = compute_season_profile(city_df)

    fig_season = go.Figure()

    fig_season.add_trace(go.Bar(
        x=season_profile["season"],
        y=season_profile["mean"],
        error_y=dict(type="data", array=season_profile["std"]),
        name="Средняя температура ± std"
    ))

    fig_season.update_layout(
        xaxis_title="Сезон",
        yaxis_title="Температура (°C)"
    )

    st.plotly_chart(fig_season, use_container_width=True)
    st.dataframe(season_profile, use_container_width=True)

    # =========================
    # Current weather via API
    # =========================

    st.markdown("## Текущая температура через OpenWeatherMap API")

    api_key = st.text_input("Введите API-ключ OpenWeatherMap", type="password")

    if api_key:
        temp_now, response = get_current_temperature_sync(selected_city, api_key)

        if temp_now is None:
            st.error(f"Ошибка API: {response}")
        else:
            current_season = get_current_season()
            season_mean, season_std = get_city_season_norm(city_df, current_season)

            lower = season_mean - 2 * season_std
            upper = season_mean + 2 * season_std

            is_normal = lower <= temp_now <= upper

            st.metric("Текущая температура", f"{temp_now:.2f} °C")
            st.write(f"Текущий сезон: **{current_season}**")
            st.write(f"Историческая норма: **[{lower:.2f}, {upper:.2f}] °C**")

            if is_normal:
                st.success("Текущая температура находится в пределах нормы.")
            else:
                st.warning("Текущая температура является аномальной относительно исторических данных.")

            st.markdown("## Сравнение sync vs async API-запросов")

            benchmark_cities = ["Berlin", "Cairo", "Dubai", "Beijing", "Moscow"]

            try:
                sync_results, sync_time, async_results, async_time = benchmark_sync_vs_async(benchmark_cities, api_key)

                bench_df = pd.DataFrame({
                    "city": benchmark_cities,
                    "sync_temp": [sync_results.get(city) for city in benchmark_cities],
                    "async_temp": [async_results.get(city) for city in benchmark_cities]
                })

                st.dataframe(bench_df, use_container_width=True)

                c1, c2 = st.columns(2)
                c1.metric("Sync запросы", f"{sync_time:.4f} сек")
                c2.metric("Async запросы", f"{async_time:.4f} сек")

                if async_time < sync_time:
                    st.info("Асинхронные запросы быстрее при получении температуры сразу для нескольких городов.")
                else:
                    st.info("На небольшом числе городов разница между sync и async может быть незначительной.")
            except Exception as e:
                st.warning(f"Не удалось провести benchmark sync vs async: {e}")

    else:
        st.info("Введите API-ключ, чтобы увидеть текущую погоду.")

else:
    st.info("Пожалуйста, загрузите CSV-файл с температурными данными.")