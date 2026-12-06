"""Streamlit-приложение для HW1: EDA, предсказание цены автомобиля и веса модели Ridge.

Запуск: streamlit run app.py
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent  # Streamlit Cloud запускает приложение из корня репозитория
MODEL_PATH = BASE_DIR / "model.pickle"
EDA_DIR = BASE_DIR / "eda"
EXAMPLE_PATH = BASE_DIR / "example_input.csv"


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


artifacts = load_artifacts()
model = artifacts["model"]
scaler = artifacts["scaler"]
encoder = artifacts["encoder"]
medians = artifacts["medians"]

NUM_COLS = list(scaler.feature_names_in_)
CAT_COLS = list(encoder.feature_names_in_)
REQUIRED_COLS = NUM_COLS + CAT_COLS


def predict(df: pd.DataFrame) -> np.ndarray:
    """Инференс как в ноутбуке: скейлинг вещественных признаков + OneHot категориальных и seats."""
    X = pd.DataFrame(
        np.hstack([
            scaler.transform(df[NUM_COLS]),
            encoder.transform(df[CAT_COLS]),
        ]),
        columns=model.feature_names_in_,
    )
    return model.predict(X)


def validate(df: pd.DataFrame) -> list[str]:
    """Проверяет, что в данных есть все нужные признаки без пропусков."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return [f"Нет обязательных колонок: {', '.join(missing)}"]

    problems = []
    nan_cols = [c for c in REQUIRED_COLS if df[c].isna().any()]
    if nan_cols:
        problems.append(f"Есть пропуски в колонках: {', '.join(nan_cols)}")
    non_numeric = [
        c for c in NUM_COLS + ["seats"] if not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        problems.append(
            f"Колонки должны быть числовыми (без единиц измерения): {', '.join(non_numeric)}"
        )
    return problems


st.set_page_config(page_title="HW1: цены автомобилей", layout="wide")
st.title("Предсказание цены автомобиля")
st.caption("Ridge-регрессия на вещественных и OneHot-категориальных признаках (HW1).")

tab_predict, tab_eda, tab_weights = st.tabs(["Предсказание", "EDA", "Веса модели"])

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.header("Разведочный анализ данных")
    st.write("Графики построены в ноутбуке по предобработанным данным.")

    st.subheader("Попарные распределения числовых признаков")
    sample = st.radio("Выборка", ["train", "test"], horizontal=True)
    st.image(str(EDA_DIR / f"pairplot_{sample}.png"))
    st.write(
        "Цена растёт с `year`, `max_power` и `engine` и падает с `km_driven`. "
        "Распределения в train и test похожи."
    )

    st.subheader("Корреляции Пирсона (train)")
    col, _ = st.columns([2, 1])
    col.image(str(EDA_DIR / "corr_heatmap.png"))
    st.write("Сильнее всего скоррелированы `engine` и `max_power`.")

    st.subheader("Цена по категориальным признакам (train, лог-шкала)")
    st.image(str(EDA_DIR / "cat_boxplots.png"))
    st.write(
        "Автомат и машины от дилеров дороже, с каждым новым владельцем цена падает: "
        "категориальные признаки информативны."
    )

# ---------------------------------------------------------------- Предсказание
with tab_predict:
    st.header("Предсказание цены")
    st.write(
        "Модель ждёт **предобработанные** признаки: числа без единиц измерения и без пропусков. "
        f"Обязательные колонки: `{'`, `'.join(REQUIRED_COLS)}`. Остальные колонки игнорируются."
    )

    mode = st.radio("Способ ввода", ["CSV-файл", "Ввести вручную"], horizontal=True)

    if mode == "CSV-файл":
        st.download_button(
            "Скачать пример CSV",
            data=EXAMPLE_PATH.read_bytes(),
            file_name="example_input.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Загрузите CSV с признаками", type="csv")
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Не удалось прочитать CSV: {e}")
                df = None

            if df is not None:
                problems = validate(df)
                if problems:
                    for p in problems:
                        st.error(p)
                else:
                    result = df[REQUIRED_COLS].copy()
                    result["predicted_price"] = predict(result).round(0)
                    st.success(f"Предсказано объектов: {len(result)}")
                    st.dataframe(result, width="stretch")
                    st.download_button(
                        "Скачать предсказания",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name="predictions.csv",
                        mime="text/csv",
                    )
    else:
        cats = dict(zip(CAT_COLS, encoder.categories_))
        with st.form("manual_input"):
            c1, c2 = st.columns(2)
            year = c1.number_input("year - год выпуска", 1980, 2030, int(medians["year"]))
            km_driven = c1.number_input(
                "km_driven - пробег, км", 0, 5_000_000, int(medians["km_driven"]), step=1000
            )
            mileage = c1.number_input(
                "mileage - км на литр", 0.0, 60.0, float(medians["mileage"]), step=0.1
            )
            engine = c1.number_input(
                "engine - объём двигателя, см³", 500, 7000, int(medians["engine"]), step=50
            )
            max_power = c1.number_input(
                "max_power - мощность, л.с.", 20.0, 700.0, float(medians["max_power"]), step=1.0
            )
            seats_options = [int(s) for s in cats["seats"]]
            seats = c2.selectbox(
                "seats - мест", seats_options, index=seats_options.index(int(medians["seats"]))
            )
            fuel = c2.selectbox("fuel - топливо", list(cats["fuel"]))
            seller_type = c2.selectbox("seller_type - продавец", list(cats["seller_type"]))
            transmission = c2.selectbox("transmission - коробка", list(cats["transmission"]))
            owner = c2.selectbox("owner - владелец", list(cats["owner"]))
            submitted = st.form_submit_button("Предсказать")

        if submitted:
            obj = pd.DataFrame([{
                "year": year, "km_driven": km_driven, "mileage": mileage,
                "engine": engine, "max_power": max_power, "seats": seats,
                "fuel": fuel, "seller_type": seller_type,
                "transmission": transmission, "owner": owner,
            }])
            price = predict(obj)[0]
            st.metric("Предсказанная цена", f"{price:,.0f}".replace(",", " "))
            if price <= 0:
                st.warning(
                    "Линейная модель выдала неположительную цену: такие признаки, "
                    "вероятно, далеко от обучающих данных."
                )

# ---------------------------------------------------------------- Веса модели
with tab_weights:
    st.header("Веса обученной модели Ridge")
    coefs = pd.Series(model.coef_, index=model.feature_names_in_, name="coef")
    coefs = coefs.reindex(coefs.abs().sort_values().index)

    fig, ax = plt.subplots(figsize=(8, 0.35 * len(coefs) + 1))
    colors = ["tab:green" if v > 0 else "tab:red" for v in coefs]
    ax.barh(coefs.index, coefs.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    col, _ = st.columns([2, 1])
    col.pyplot(fig)

    st.markdown(
        "- Вещественные признаки стандартизированы: вес - изменение цены при росте признака "
        "на одно стандартное отклонение.\n"
        "- OneHot-признаки закодированы с `drop=\"first\"`: вес - разница в цене относительно "
        "отброшенной (первой по алфавиту) категории: `fuel=CNG`, `seller_type=Dealer`, "
        "`transmission=Automatic`, `owner=First Owner`, `seats=2`.\n"
        "- Свободный член: " + f"{model.intercept_:,.0f}".replace(",", " ")
    )
    st.dataframe(
        coefs.sort_values(key=abs, ascending=False).round(0).to_frame(),
        width="stretch",
    )
