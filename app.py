import pandas as pd
import streamlit as st
from PIL import Image
import time
import os
from dotenv import load_dotenv
from model import (
    open_data,
    preprocess_data,
    split_data,
    load_model,
    predict,
    fit_and_save_model_from_file
)

# Загрузка переменных окружения
load_dotenv()

# ==================== КОНФИГУРАЦИЯ ====================

DATA_PATH = os.getenv('DATA_PATH', 'data/titanic_dataset_train.csv')
MODEL_PATH = os.getenv('MODEL_PATH', 'data/model_weights.mw')


# ==================== КЭШИРОВАНИЕ ====================

@st.cache_data
def load_training_data():
    """Загрузка данных с кэшированием"""
    return open_data(DATA_PATH)


@st.cache_resource
def load_ml_model():
    """Загрузка модели с кэшированием"""
    try:
        return load_model(MODEL_PATH)
    except FileNotFoundError:
        st.warning("⚠️ Модель не найдена. Выполняется обучение...")
        with st.spinner("🔄 Обучение модели..."):
            accuracy = fit_and_save_model_from_file(DATA_PATH, MODEL_PATH)
            if accuracy:
                st.success(f"✅ Модель успешно обучена (точность: {accuracy:.2%})")
                return load_model(MODEL_PATH)
            else:
                st.error("❌ Не удалось обучить модель")
                return None


# ==================== МОРСКОЙ CSS ====================

def apply_marine_theme():
    """Применение морской темы"""
    st.markdown("""
    <style>
        /* Основные цвета */
        .stApp {
            background: linear-gradient(135deg, #F0F8FF 0%, #E3F2FD 100%);
        }

        /* Заголовки */
        .main-header {
            font-size: 3rem;
            background: linear-gradient(120deg, #0077B6, #00B4D8, #90E0EF);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: bold;
            margin-bottom: 0.5rem;
            text-shadow: 2px 2px 4px rgba(0,119,182,0.3);
        }

        .sub-header {
            font-size: 1.3rem;
            color: #023E8A;
            margin-bottom: 2rem;
            font-style: italic;
        }

        /* Карточки и контейнеры */
        .css-1r6slb0, .css-1v0mbdj, .css-18e3th9 {
            background: rgba(255, 255, 255, 0.7) !important;
            backdrop-filter: blur(10px) !important;
            border-radius: 20px !important;
            border: 1px solid rgba(0, 119, 182, 0.2) !important;
            box-shadow: 0 8px 32px rgba(0, 119, 182, 0.1) !important;
        }

        /* Боковая панель */
        .css-1d391kg {
            background: linear-gradient(180deg, #023E8A 0%, #0077B6 100%) !important;
        }

        .css-1d391kg .stSelectbox label,
        .css-1d391kg .stSlider label,
        .css-1d391kg .stCheckbox label,
        .css-1d391kg .stExpander {
            color: #FFFFFF !important;
        }

        .css-1d391kg .stExpander {
            background: rgba(255, 255, 255, 0.1) !important;
            border-radius: 10px !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
        }

        .css-1d391kg .stExpander .streamlit-expanderHeader {
            color: #FFFFFF !important;
        }

        .css-1d391kg .stSelectbox div[data-baseweb="select"] {
            background-color: rgba(255, 255, 255, 0.1) !important;
            border-radius: 5px !important;
        }

        .css-1d391kg .stSelectbox label {
            color: #FFFFFF !important;
        }

        .css-1d391kg .stSlider label {
            color: #FFFFFF !important;
        }

        /* Кнопки */
        .stButton > button {
            background: linear-gradient(135deg, #0077B6, #00B4D8) !important;
            color: white !important;
            border: none !important;
            border-radius: 30px !important;
            padding: 10px 30px !important;
            font-weight: bold !important;
            box-shadow: 0 4px 15px rgba(0, 119, 182, 0.4) !important;
            transition: all 0.3s ease !important;
        }

        .stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 20px rgba(0, 119, 182, 0.6) !important;
        }

        .stButton > button:active {
            transform: translateY(0px) !important;
        }

        /* Метрики */
        .stMetric {
            background: rgba(255, 255, 255, 0.7) !important;
            backdrop-filter: blur(10px) !important;
            border-radius: 15px !important;
            padding: 15px !important;
            border: 1px solid rgba(0, 119, 182, 0.2) !important;
            box-shadow: 0 4px 15px rgba(0, 119, 182, 0.1) !important;
        }

        .stMetric .stMetricLabel {
            color: #023E8A !important;
        }

        .stMetric .stMetricValue {
            color: #0077B6 !important;
        }

        /* Прогресс-бар */
        .stProgress > div > div > div {
            background: linear-gradient(90deg, #0077B6, #00B4D8, #90E0EF) !important;
        }

        /* Info, Success, Warning, Error */
        .stAlert {
            border-radius: 15px !important;
            border-left: 5px solid !important;
        }

        .stAlert[data-baseweb="notification"] {
            background: rgba(255, 255, 255, 0.8) !important;
            backdrop-filter: blur(10px) !important;
        }

        /* Изображения */
        .stImage {
            border-radius: 20px !important;
            box-shadow: 0 8px 32px rgba(0, 119, 182, 0.2) !important;
        }

        /* Анимация волн */
        @keyframes wave {
            0% { transform: translateX(0) translateZ(0) scaleY(1); }
            50% { transform: translateX(-25%) translateZ(0) scaleY(0.8); }
            100% { transform: translateX(-50%) translateZ(0) scaleY(1); }
        }

        .wave-container {
            position: fixed;
            bottom: 0;
            left: 0;
            width: 100%;
            height: 100px;
            overflow: hidden;
            z-index: 0;
            pointer-events: none;
        }

        .wave {
            position: absolute;
            bottom: 0;
            left: 0;
            width: 200%;
            height: 100%;
            background: repeating-linear-gradient(90deg, 
                transparent, 
                transparent 50%, 
                rgba(0, 180, 216, 0.1) 50%, 
                rgba(0, 180, 216, 0.1) 100%
            );
            background-size: 200% 100%;
            animation: wave 10s linear infinite;
        }

        .wave:nth-child(1) {
            background: rgba(0, 119, 182, 0.05);
            animation-duration: 12s;
        }

        .wave:nth-child(2) {
            background: rgba(0, 180, 216, 0.05);
            animation-duration: 8s;
            animation-delay: -2s;
        }

        /* Адаптивность для мобильных устройств */
        @media (max-width: 768px) {
            .main-header {
                font-size: 2rem;
            }

            .sub-header {
                font-size: 1rem;
            }
        }
    </style>

    <!-- Волны на фоне -->
    <div class="wave-container">
        <div class="wave"></div>
        <div class="wave"></div>
    </div>
    """, unsafe_allow_html=True)


# ==================== ОСНОВНЫЕ ФУНКЦИИ ====================

def show_main_page():
    """Отображение главной страницы"""
    try:
        image = Image.open('data/titanic.jpg')
    except:
        image = None

    st.set_page_config(
        layout="wide",
        initial_sidebar_state="expanded",
        page_title="Titanic Survival - Морской прогноз",
        page_icon="🚢",
    )

    # Применение морской темы
    apply_marine_theme()

    # Заголовок с морской тематикой
    st.markdown('<p class="main-header">🚢 Титаник: Шансы на Выживание</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">🌊 Морской прогноз: определите судьбу пассажира</p>', unsafe_allow_html=True)

    # Колонки для красивого отображения
    col1, col2 = st.columns([2, 1])

    with col1:
        if image:
            st.image(image, width=None, use_container_width=True)

        # Информационное описание с морской тематикой
        with st.expander("🌊 О морском прогнозе", expanded=False):
            st.markdown("""
            ### ⚓ Как работает мой морской прогноз?

            **"Титаник"** — легендарное судно, но даже оно не устояло перед силой океана. 
            Данное приложение использует **машинное обучение** для предсказания выживаемости 
            пассажиров на основе исторических данных.

            **🌊 Факторы морского прогноза:**
            - 👤 **Пол и возраст** — "Женщины и дети вперед!"
            - 🎫 **Класс билета** — приоритет первого класса
            - 👨‍👩‍👧‍👦 **Семья** — кто был с Вами на борту
            - ⚓ **Порт посадки** — откуда началось Ваше путешествие

            **🧭 Как использовать:**
            1. Введите данные пассажира в морской панели
            2. Нажмите "🚀 Погрузиться в прогноз"
            3. Получите шансы на выживание 🌊
            """)

    with col2:
        # Морская статистика
        st.markdown("### 📊 Морская статистика")
        stats = get_statistics()
        if stats:
            st.metric("👥 Всего пассажиров", f"{stats['total']:,}", help="Общее количество пассажиров в обучении")
            st.metric("✅ Выживаемость", f"{stats['survival_rate']:.1%}",
                      delta="Шансы", help="Общий процент выживших")

            # Мини-график выживаемости по классам
            st.markdown("#### 🎫 Выживаемость по классам")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("🥇 1-й", f"{stats['class_1']:.1%}")
            with col_b:
                st.metric("🥈 2-й", f"{stats['class_2']:.1%}")
            with col_c:
                st.metric("🥉 3-й", f"{stats['class_3']:.1%}")


def get_statistics():
    """Получение статистики для отображения"""
    train_df = load_training_data()
    if train_df is None:
        return None

    stats = {
        'total': len(train_df),
        'survival_rate': train_df['Survived'].mean(),
        'male_survival': train_df[train_df['Sex'] == 'male']['Survived'].mean(),
        'female_survival': train_df[train_df['Sex'] == 'female']['Survived'].mean(),
        'avg_age': train_df['Age'].mean(),
        'class_1': train_df[train_df['Pclass'] == 1]['Survived'].mean(),
        'class_2': train_df[train_df['Pclass'] == 2]['Survived'].mean(),
        'class_3': train_df[train_df['Pclass'] == 3]['Survived'].mean(),
    }
    return stats


def write_user_data(df):
    """Отображение данных пользователя в морском стиле"""
    st.markdown("### 📋 Данные пассажира")

    col1, col2, col3 = st.columns(3)

    with col1:
        sex_label = "🚺 Женщина" if df['Sex'].iloc[0] == "female" else "🚹 Мужчина"
        st.metric("👤 Пол", sex_label)
        if 'Age' in df.columns and df['Age'].iloc[0] is not None:
            st.metric("🎂 Возраст", f"{df['Age'].iloc[0]:.0f} лет", help="Возраст пассажира")
        else:
            st.metric("🎂 Возраст", "Не указан")

    with col2:
        pclass_label = {1: "🥇 Первый", 2: "🥈 Второй", 3: "🥉 Третий"}.get(df['Pclass'].iloc[0], "Не указан")
        st.metric("🎫 Класс", pclass_label)
        embarked_label = {"C": "⚓ Шербур", "Q": "⚓ Квинстаун", "S": "⚓ Саутгемптон"}.get(df['Embarked'].iloc[0],
                                                                                         "Не указан")
        st.metric("🚢 Порт", embarked_label)

    with col3:
        st.metric("👫 Братья/сестры/супруги", f"{int(df['SibSp'].iloc[0])}")
        st.metric("👶 Дети/родители", f"{int(df['Parch'].iloc[0])}")


def write_prediction(prediction, prediction_proba):
    """Отображение результатов предсказания в морском стиле"""
    st.markdown("### 🎯 Морской прогноз")

    proba_positive = prediction_proba[1] if prediction == 1 else prediction_proba[0]

    col1, col2 = st.columns([1, 2])

    with col1:
        if prediction == 1:
            st.success("🚢 **ВЫЖИВЕТ**")
            st.markdown("🌊 Пассажир достигнет берега!")
            st.balloons()
        else:
            st.error("💧 **НЕ ВЫЖИВЕТ**")
            st.markdown("🌊 Увы, океан оказался сильнее...")

        result_text = "🏆 Ура! Жизнь спасена!" if prediction == 1 else "🌊 Прощай, старый друг..."
        st.markdown(f"**{result_text}**")

    with col2:
        st.markdown("#### 🌊 Вероятность выживания")

        # Создаем красивый прогресс-бар с морским градиентом
        st.markdown(f"""
        <div style="background: linear-gradient(90deg, #023E8A, #0077B6, #00B4D8, #90E0EF);
                    border-radius: 20px;
                    height: 30px;
                    width: {proba_positive * 100}%;
                    transition: width 1s ease-in-out;
                    box-shadow: 0 4px 15px rgba(0, 119, 182, 0.3);
                    margin: 10px 0;">
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"<h3 style='text-align: center; color: #023E8A;'>{proba_positive:.1%}</h3>",
                    unsafe_allow_html=True)

    # Интерпретация с морской тематикой
    st.markdown("---")
    st.markdown("#### 🧭 Интерпретация")

    if proba_positive > 0.7:
        st.success("⚓ **Высокая уверенность** - шлюпки ждут пассажира!")
    elif proba_positive > 0.4:
        st.warning("🌊 **Средняя уверенность** - море непредсказуемо...")
    else:
        st.info("💧 **Низкая уверенность** - океан готовит испытания")


def sidebar_input_features():
    """Создание элементов ввода с морской тематикой"""

    st.sidebar.markdown("### 🧭 Введите данные пассажира")

    with st.sidebar.expander("👤 Личная информация", expanded=True):
        sex = st.selectbox(
            "Пол пассажира",
            ("Мужской", "Женский"),
            help="🚺 Женщины имели приоритет при эвакуации"
        )

        age = st.slider(
            "Возраст (лет)",
            min_value=1,
            max_value=80,
            value=30,
            step=1,
            help="🎂 Возраст влияет на шансы выживания"
        )

    with st.sidebar.expander("🎫 Информация о билете", expanded=True):
        pclass = st.selectbox(
            "Класс билета",
            ("Первый", "Второй", "Третий"),
            help="🥇 Пассажиры первого класса имели больше шансов"
        )

        embarked = st.selectbox(
            "Порт посадки",
            ("Шербур (C)", "Квинстаун (Q)", "Саутгемптон (S)"),
            help="⚓ Откуда началось путешествие"
        )

    with st.sidebar.expander("👨‍👩‍👧‍👦 Семейное положение", expanded=True):
        sib_sp = st.slider(
            "👫 Братья/сестры/супруги на борту",
            min_value=0,
            max_value=8,
            value=0,
            step=1,
            help="Количество родственников, путешествующих с вами"
        )

        par_ch = st.slider(
            "👶 Дети/родители на борту",
            min_value=0,
            max_value=8,
            value=0,
            step=1,
            help="Ваши дети или родители на борту"
        )

    # Словарь перевода значений
    translation = {
        "Мужской": "male",
        "Женский": "female",
        "Шербур (C)": "C",
        "Квинстаун (Q)": "Q",
        "Саутгемптон (S)": "S",
        "Первый": 1,
        "Второй": 2,
        "Третий": 3,
    }

    # Формирование данных
    data = {
        "Pclass": translation[pclass],
        "Sex": translation[sex],
        "Age": float(age),
        "SibSp": sib_sp,
        "Parch": par_ch,
        "Embarked": translation[embarked]
    }

    df = pd.DataFrame(data, index=[0])
    return df


def show_statistics():
    """Отображение статистики в боковой панели"""
    stats = get_statistics()
    if stats is None:
        return

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Морская статистика")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("👥 Пассажиров", f"{stats['total']:,}")
    with col2:
        st.metric("✅ Выживаемость", f"{stats['survival_rate']:.0%}")

    with st.sidebar.expander("📈 Детальный анализ"):
        st.markdown(f"""
        #### 👤 По полу:
        - 🚹 **Мужчины**: {stats['male_survival']:.1%} выжили
        - 🚺 **Женщины**: {stats['female_survival']:.1%} выжили

        #### 🎫 По классам:
        - 🥇 **Первый класс**: {stats['class_1']:.1%}
        - 🥈 **Второй класс**: {stats['class_2']:.1%}
        - 🥉 **Третий класс**: {stats['class_3']:.1%}

        #### 📊 Общая статистика:
        - **Средний возраст**: {stats['avg_age']:.1f} лет
        - **Всего пассажиров**: {stats['total']:,}
        """)


def process_side_bar_inputs():
    """Обработка ввода данных через боковую панель"""

    # Заголовок боковой панели
    st.sidebar.markdown("""
        <style>
        .sidebar-header {
            font-size: 1.5rem;
            font-weight: bold;
            color: #FFFFFF;
            margin-bottom: 1rem;
            text-align: center;
            text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        }
        </style>
    """, unsafe_allow_html=True)
    #st.sidebar.markdown('<p class="sidebar-header">🧭 Морской навигатор</p>', unsafe_allow_html=True)

    # Получение данных от пользователя
    user_input_df = sidebar_input_features()

    # Кнопка для предсказания
    predict_button = st.sidebar.button("🚀 Погрузиться в прогноз", use_container_width=True, type="primary")

    # Показываем статистику
    show_statistics()

    # Кнопка сброса кэша
    if st.sidebar.button("🗑️ Очистить кэш", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.sidebar.success("✅ Кэш очищен!")
        st.rerun()

    if predict_button:
        try:
            # Проверка наличия модели
            model = load_ml_model()
            if model is None:
                st.error("❌ Модель не загружена. Проверьте данные.")
                return

            with st.spinner("⏳ Прогноз погружается в морские глубины..."):
                progress_bar = st.progress(0)

                # Шаг 1: Загрузка данных
                progress_bar.progress(25)
                time.sleep(0.3)

                train_df = load_training_data()
                if train_df is None:
                    progress_bar.empty()
                    st.error("❌ Не удалось загрузить данные обучения")
                    return

                train_X_df, _ = split_data(train_df)
                full_X_df = pd.concat((user_input_df, train_X_df), axis=0)

                # Шаг 2: Предобработка
                progress_bar.progress(50)
                time.sleep(0.3)

                preprocessed_X_df = preprocess_data(full_X_df, test=False)
                if preprocessed_X_df is None:
                    progress_bar.empty()
                    st.error("❌ Ошибка при предобработке данных")
                    return

                user_X_df = preprocessed_X_df[:1]

                # Шаг 3: Предсказание
                progress_bar.progress(75)
                time.sleep(0.3)

                prediction, prediction_proba = predict(model, user_X_df)

                # Шаг 4: Завершение
                progress_bar.progress(100)
                time.sleep(0.3)
                progress_bar.empty()

            # Отображение результатов
            write_user_data(user_input_df)
            st.markdown("---")
            write_prediction(prediction, prediction_proba)

            # Дополнительная информация о модели
            with st.expander("⚓ Подробнее о модели"):
                st.markdown("""
                **🌊 Модель прогнозирования:**
                - Алгоритм: **Random Forest Classifier** 🌲
                - Количество деревьев: 100
                - Глубина: 10
                - Точность: ~82%

                **🧭 Основные факторы:**
                - Пол и возраст
                - Класс билета
                - Семейное положение
                - Порт посадки
                """)

        except Exception as e:
            st.error(f"❌ Ошибка в морском прогнозе: {str(e)}")
            st.info("🔄 Проверьте данные и попробуйте снова")
    else:
        # Показываем сообщение, если кнопка не нажата
        st.info("🧭 Введите данные пассажира в морской панели и нажмите 'Погрузиться в прогноз'")


def process_main_page():
    """Главная функция приложения"""
    show_main_page()
    process_side_bar_inputs()


# ==================== ЗАПУСК ПРИЛОЖЕНИЯ ====================

if __name__ == "__main__":
    # Проверка наличия модели при первом запуске
    if not os.path.exists(MODEL_PATH):
        st.info("🔄 Модель не найдена. Выполняется обучение...")
        with st.spinner("⏳ Обучение модели..."):
            accuracy = fit_and_save_model_from_file(DATA_PATH, MODEL_PATH)
            if accuracy:
                st.success(f"✅ Модель успешно обучена с точностью {accuracy:.2%}")
                st.rerun()
            else:
                st.error("❌ Не удалось обучить модель. Проверьте наличие данных.")
                st.stop()

    process_main_page()