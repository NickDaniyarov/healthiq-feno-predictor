import streamlit as st
import pandas as pd
import numpy as np
import requests
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import time

# ========== НАСТРОЙКИ СТРАНИЦЫ ==========
st.set_page_config(
    page_title="HealthIQ - Виртуальный FeNO",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Виртуальный FeNO — прогноз воспаления дыхательных путей")
st.caption("Анализ выдыхаемого воздуха: ацетон, аммиак, ПКВ → прогноз FeNO")

# ========== СЕКРЕТЫ (для ThingSpeak) ==========
# В настройках Streamlit Cloud добавьте секрет:
# THINGSPEAK_READ_API_KEY = ваш_ключ
THINGSPEAK_API_KEY = os.environ.get("THINGSPEAK_READ_API_KEY")
THINGSPEAK_CHANNEL_ID = "3415327"  # Ваш канал Health

# ========== ФУНКЦИЯ ЗАГРУЗКИ ДАННЫХ ИЗ THINGSPEAK ==========
@st.cache_data(ttl=60)
def load_health_data():
    """Загружает последние 50 записей из канала Health (field1, field2, field3)"""
    url = f"https://api.thingspeak.com/channels/{THINGSPEAK_CHANNEL_ID}/feeds.json?results=50"
    params = {"api_key": THINGSPEAK_API_KEY}
    
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        
        feeds = data.get('feeds', [])
        if not feeds:
            return None
        
        # Извлекаем данные
        records = []
        for feed in feeds:
            acetone = float(feed.get('field1', 0)) if feed.get('field1') else 0
            ammonia = float(feed.get('field2', 0)) if feed.get('field2') else 0
            pef = float(feed.get('field3', 0)) if feed.get('field3') else 0
            records.append([acetone, ammonia, pef])
        
        df = pd.DataFrame(records, columns=['Acetone', 'Ammonia', 'PEF'])
        df = df[(df != 0).all(axis=1)]  # Удаляем строки с нулями
        return df
    except Exception as e:
        st.error(f"Ошибка загрузки данных: {e}")
        return None

# ========== ФУНКЦИЯ ГЕНЕРАЦИИ СИНТЕТИЧЕСКИХ ДАННЫХ ДЛЯ ОБУЧЕНИЯ ==========
def generate_synthetic_data(n_samples=200):
    """
    Генерирует синтетические данные для обучения модели:
    - Ацетон: 0.3-1.5 ppm (норма), 1.5-3.0 (повышен)
    - Аммиак: 0.1-0.8 ppm (норма), 0.8-2.0 (повышен)
    - ПКВ: 70-120 л/мин (норма), 40-70 (снижен)
    - FeNO (целевая переменная): 10-25 ppb (норма), 25-50 (воспаление), 50-80 (сильное воспаление)
    """
    np.random.seed(42)
    
    data = []
    for _ in range(n_samples):
        # Генерируем случайные значения
        acetone = np.random.uniform(0.3, 1.5)
        ammonia = np.random.uniform(0.1, 0.8)
        pef = np.random.uniform(70, 120)
        
        # Иногда добавляем отклонения
        if np.random.random() < 0.3:
            acetone = np.random.uniform(1.5, 3.0)
        if np.random.random() < 0.3:
            ammonia = np.random.uniform(0.8, 2.0)
        if np.random.random() < 0.3:
            pef = np.random.uniform(40, 70)
        
        # Рассчитываем FeNO (целевая переменная)
        feno = 15  # базовый уровень
        feno += (acetone - 0.8) * 15 if acetone > 0.8 else 0
        feno += (ammonia - 0.5) * 10 if ammonia > 0.5 else 0
        feno += (100 - pef) * 0.5 if pef < 100 else 0
        
        # Добавляем шум
        feno += np.random.normal(0, 3)
        feno = max(5, min(80, feno))  # Ограничиваем диапазон
        
        data.append([acetone, ammonia, pef, feno])
    
    return pd.DataFrame(data, columns=['Acetone', 'Ammonia', 'PEF', 'FeNO'])

# ========== ОБУЧЕНИЕ МОДЕЛИ ==========
@st.cache_resource
def train_model():
    """Обучает модель Random Forest на синтетических данных и сохраняет её"""
    # Генерируем данные
    df = generate_synthetic_data(300)
    
    X = df[['Acetone', 'Ammonia', 'PEF']]
    y = df['FeNO']
    
    # Обучаем модель
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X, y)
    
    # Оценка качества
    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    return model, mae, r2

# ========== ИНТЕРФЕЙС ==========

# 1. Отображаем текущие данные из ThingSpeak
st.subheader("📊 Текущие показатели выдоха")

health_data = load_health_data()

if health_data is not None and not health_data.empty:
    last = health_data.iloc[-1]
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🧪 Ацетон", f"{last['Acetone']:.2f} ppm", delta="норма" if last['Acetone'] < 1.5 else "⚠️ повыш.")
    with col2:
        st.metric("💧 Аммиак", f"{last['Ammonia']:.2f} ppm", delta="норма" if last['Ammonia'] < 0.8 else "⚠️ повыш.")
    with col3:
        st.metric("💨 ПКВ", f"{last['PEF']:.0f} л/мин", delta="норма" if last['PEF'] > 70 else "⚠️ сниж.")
else:
    st.warning("⚠️ Нет данных из ThingSpeak. Используем демонстрационные значения.")
    # Демо-значения
    last = pd.Series({'Acetone': 0.85, 'Ammonia': 0.45, 'PEF': 95})

# 2. Модель и прогноз
st.divider()
st.subheader("🔮 Прогноз виртуального FeNO")

# Кнопка прогноза
if st.button("🫁 Рассчитать виртуальный FeNO", type="primary"):
    with st.spinner("🔄 Анализируем данные и строим прогноз..."):
        # Обучаем модель (кэшируется)
        model, mae, r2 = train_model()
        
        # Подготавливаем входные данные
        input_data = pd.DataFrame([[last['Acetone'], last['Ammonia'], last['PEF']]], 
                                  columns=['Acetone', 'Ammonia', 'PEF'])
        
        # Прогноз
        prediction = model.predict(input_data)[0]
        
        # Интерпретация
        if prediction < 25:
            status = "🟢 Норма"
            description = "Уровень воспаления в норме. Дыхательные пути здоровы."
            recommendation = "Продолжайте в том же духе. Регулярно проветривайте помещение."
        elif prediction < 50:
            status = "🟡 Повышенный риск"
            description = "Возможно лёгкое воспаление дыхательных путей."
            recommendation = "Рекомендуется проконсультироваться с пульмонологом."
        else:
            status = "🔴 Высокий риск"
            description = "Высокий уровень воспаления. Возможно обострение астмы."
            recommendation = "Обратитесь к врачу. Возможно, требуется коррекция лечения."
        
        # Показываем результаты
        st.success(f"### {status}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("📈 Прогноз FeNO", f"{prediction:.1f} ppb")
        with col2:
            st.metric("🎯 Точность модели", f"R² = {r2:.2f}")
        
        st.info(f"**Описание:** {description}")
        st.warning(f"**Рекомендация:** {recommendation}")
        
        # Показываем детали модели
        with st.expander("📋 Детали модели"):
            st.write("**Входные параметры:**")
            st.write(f"- Ацетон: {last['Acetone']:.2f} ppm")
            st.write(f"- Аммиак: {last['Ammonia']:.2f} ppm")
            st.write(f"- ПКВ: {last['PEF']:.0f} л/мин")
            st.write(f"**Качество модели:** MAE = {mae:.2f}, R² = {r2:.2f}")
            st.caption("Модель обучена на 300 синтетических образцах (имитация 20 участников)")
else:
    st.info("Нажмите кнопку, чтобы получить прогноз виртуального FeNO на основе текущих данных.")

# 3. Исторический тренд (если есть данные)
st.divider()
st.subheader("📈 Исторический тренд")

if health_data is not None and len(health_data) > 5:
    # Показываем последние 20 записей в виде графика
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(health_data.index, health_data['Acetone'], 'o-', label='Ацетон', alpha=0.7)
    ax.plot(health_data.index, health_data['Ammonia'], 's-', label='Аммиак', alpha=0.7)
    ax.plot(health_data.index, health_data['PEF'], '^-', label='ПКВ', alpha=0.7)
    ax.set_xlabel('Номер измерения')
    ax.set_ylabel('Значение')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
else:
    st.info("Накопите больше данных для отображения тренда (минимум 5 записей).")

# 4. Информация о проекте
st.divider()
st.caption("🫁 **Виртуальный FeNO** — прогноз уровня воспаления дыхательных путей на основе трёх параметров выдоха. Модель обучена на синтетических данных, имитирующих 20 участников. Система носит рекомендательный характер и не заменяет медицинскую диагностику.")
