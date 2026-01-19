"""
FinOlimp Data Science - Final Stage
Обработка данных для прогнозирования цены золота (XAU/USD)

Автор: [Ваше имя]
Дата: 2026-01-19

Требования:
- Python 3.8+
- pandas
- numpy
- openpyxl

Файлы данных:
1. gold_prices.csv - Цена золота
2. dxy_index.xlsx - Индекс доллара
3. treasury_10y.csv - Доходность 10Y Treasury
4. vix_index.csv - Индекс волатильности VIX
5. sp500.csv - Индекс S&P 500
6. oil_brent.txt - Цена нефти Brent
7. fed_rate.json - Ключевая ставка ФРС
8. silver_prices.csv - Цена серебра
9. usd_cny.xlsx - Курс USD/CNY
10. inflation_cpi.xlsx - Инфляция CPI

Шаги обработки:
1. Загрузка всех файлов
2. Приведение дат к формату YYYY-MM-DD
3. Очистка данных (дубликаты, пропуски)
4. Объединение в единый датасет
5. Расчёт SMA-7 для золота
6. Вычисление корреляции Пирсона между gold_sma_7 и dxy
"""

import pandas as pd
import numpy as np
import json
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# Путь к папке с данными
DATA_PATH = 'материал/'


def clean_numeric_value(value):
    """
    Преобразование значения в число.
    Заменяет запятые на точки, убирает пробелы, обрабатывает н/д, N/A, #Н/Д и т.п.
    """
    if pd.isna(value):
        return np.nan
    
    if isinstance(value, (int, float)):
        return float(value) if not pd.isna(value) else np.nan
    
    value = str(value).strip()
    
    # Обработка различных вариантов отсутствующих данных
    na_values = ['н/д', 'n/a', '#н/д', '-', '', 'nan', 'null', 'none']
    if value.lower() in na_values:
        return np.nan
    
    # Убираем невидимые символы (например, zero-width space)
    value = value.replace('\u200b', '')
    
    # Замена запятой на точку
    value = value.replace(',', '.')
    
    # Убираем пробелы
    value = value.replace(' ', '')
    
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def load_gold_prices():
    """
    Загрузка данных о цене золота из gold_prices.csv
    """
    print("📊 Загрузка gold_prices.csv...")
    
    # Чтение с разделителем точка с запятой и пропуском последней пустой строки
    df = pd.read_csv(DATA_PATH + 'gold_prices.csv', 
                     sep=';', 
                     encoding='utf-8',
                     dtype=str)
    
    # Удаление полностью пустых строк
    df = df.dropna(how='all')
    
    # Переименование колонок
    df.columns = ['date', 'gold_price']
    
    # Преобразование даты (формат DD.MM.YYYY)
    df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y', errors='coerce', dayfirst=True)
    
    # Очистка числовых значений
    df['gold_price'] = df['gold_price'].apply(clean_numeric_value)
    
    # Удаление строк где дата невалидна
    df = df.dropna(subset=['date'])
    
    # Удаление дубликатов
    df = df.drop_duplicates()
    
    # Обработка аномальных значений (например, 150.0 вместо 2150.0, или 25000.0)
    # Цена золота обычно в диапазоне 1500-5000 USD
    median_price = df['gold_price'].median()
    df.loc[(df['gold_price'] < 500) | (df['gold_price'] > 10000), 'gold_price'] = np.nan
    
    print(f"   ✓ Загружено {len(df)} записей")
    print(f"   ✓ Диапазон дат: {df['date'].min()} - {df['date'].max()}")
    
    return df[['date', 'gold_price']]


def load_dxy_index():
    """
    Загрузка индекса доллара из dxy_index.xlsx
    """
    print("📊 Загрузка dxy_index.xlsx...")
    
    # Проверяем листы в файле
    xl = pd.ExcelFile(DATA_PATH + 'dxy_index.xlsx')
    
    # Ищем лист с данными (обычно 'Data' или первый лист с данными)
    sheet_name = 'Data' if 'Data' in xl.sheet_names else xl.sheet_names[0]
    
    # Читаем файл
    df = pd.read_excel(DATA_PATH + 'dxy_index.xlsx', sheet_name=sheet_name, header=None)
    
    # Ищем строку с заголовками
    header_row = None
    for idx in range(min(10, len(df))):
        row_str = ' '.join(df.iloc[idx].astype(str).str.lower())
        if 'date' in row_str or 'dxy' in row_str:
            header_row = idx
            break
    
    if header_row is not None:
        df = pd.read_excel(DATA_PATH + 'dxy_index.xlsx', sheet_name=sheet_name, header=header_row)
    
    # Очистка колонок
    df.columns = df.columns.astype(str).str.strip()
    
    # Поиск колонок
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower()]
    if not date_cols:
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    
    # Вторая колонка - значение
    value_cols = [col for col in df.columns if col != date_col]
    if not value_cols:
        print(f"   ⚠️  Не найдена колонка со значениями")
        return pd.DataFrame(columns=['date', 'dxy'])
    value_col = value_cols[0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'dxy']
    
    # Преобразование даты
    df['date'] = pd.to_datetime(df['date'], errors='coerce', dayfirst=True)
    df['dxy'] = pd.to_numeric(df['dxy'], errors='coerce')
    
    # Удаление пропусков и дубликатов
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'dxy']]


def load_treasury_10y():
    """
    Загрузка доходности 10Y Treasury из treasury_10y.csv
    """
    print("📊 Загрузка treasury_10y.csv...")
    
    # Чтение с пробелами вокруг разделителя
    df = pd.read_csv(DATA_PATH + 'treasury_10y.csv', dtype=str, skipinitialspace=True)
    
    # Очистка имён колонок от пробелов
    df.columns = df.columns.str.strip()
    
    # Поиск колонки с датой
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower()]
    if not date_cols:
        # Если не нашли, берём первую колонку
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    
    value_col = [col for col in df.columns if col != date_col][0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'treasury_10y']
    
    # Преобразование даты (пробуем разные форматы)
    df['date'] = df['date'].str.strip()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['treasury_10y'] = df['treasury_10y'].apply(clean_numeric_value)
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'treasury_10y']]


def load_vix_index():
    """
    Загрузка индекса волатильности VIX из vix_index.csv
    """
    print("📊 Загрузка vix_index.csv...")
    
    df = pd.read_csv(DATA_PATH + 'vix_index.csv', dtype=str, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    
    # Поиск колонки с датой
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower()]
    if not date_cols:
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    value_col = [col for col in df.columns if col != date_col][0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'vix']
    
    df['date'] = df['date'].str.strip()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['vix'] = df['vix'].apply(clean_numeric_value)
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'vix']]


def load_sp500():
    """
    Загрузка индекса S&P 500 из sp500.csv
    """
    print("📊 Загрузка sp500.csv...")
    
    # Файл в кодировке cp1251 с разделителем ;
    df = pd.read_csv(DATA_PATH + 'sp500.csv', 
                     dtype=str, 
                     encoding='cp1251',
                     sep=';',
                     skipinitialspace=True)
    df.columns = df.columns.str.strip()
    
    # Поиск колонки с датой
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower()]
    if not date_cols:
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    value_col = [col for col in df.columns if col != date_col][0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'sp500']
    
    df['date'] = df['date'].str.strip()
    df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y', errors='coerce', dayfirst=True)
    df['sp500'] = df['sp500'].apply(clean_numeric_value)
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'sp500']]


def load_oil_brent():
    """
    Загрузка цены нефти Brent из oil_brent.txt
    """
    print("📊 Загрузка oil_brent.txt...")
    
    # TXT файл с табуляцией и комментариями
    df = pd.read_csv(DATA_PATH + 'oil_brent.txt', 
                     sep='\t', 
                     dtype=str,
                     encoding='utf-8',
                     comment='#',
                     skipinitialspace=True)
    
    # Удаляем пустые строки
    df = df.dropna(how='all')
    
    # Очистка имён колонок
    df.columns = df.columns.str.strip()
    
    # Поиск колонки с датой
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower()]
    if not date_cols:
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    
    value_cols = [col for col in df.columns if col != date_col]
    if not value_cols:
        print(f"   ⚠️  Не найдена колонка со значениями")
        return pd.DataFrame(columns=['date', 'oil_brent'])
    value_col = value_cols[0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'oil_brent']
    
    # Преобразование даты (различные форматы)
    df['date'] = df['date'].str.strip()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['oil_brent'] = df['oil_brent'].apply(clean_numeric_value)
    
    # Обработка аномальных значений для нефти (обычно 20-200 USD/barrel)
    df.loc[(df['oil_brent'] < 10) | (df['oil_brent'] > 300), 'oil_brent'] = np.nan
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'oil_brent']]


def load_fed_rate():
    """
    Загрузка ключевой ставки ФРС из fed_rate.json
    """
    print("📊 Загрузка fed_rate.json...")
    
    with open(DATA_PATH + 'fed_rate.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Извлечение данных из JSON
    observations = data['observations']
    
    records = []
    for obs in observations:
        # Извлекаем дату из effective_date (timestamp в миллисекундах)
        effective_date = obs['data'].get('effective_date')
        
        # Пропускаем записи без даты
        if effective_date is None:
            continue
        
        # Конвертируем timestamp в дату
        # Timestamp может быть строкой или числом, и в миллисекундах или секундах
        if isinstance(effective_date, str):
            effective_date = int(effective_date)
        
        # Если timestamp > 10^12, значит это миллисекунды
        if effective_date > 10**12:
            date = pd.to_datetime(effective_date, unit='ms')
        else:
            date = pd.to_datetime(effective_date, unit='s')
        
        # Извлекаем значение ставки (используем верхний предел)
        rate_upper = obs['data'].get('rate_upper')
        
        if rate_upper is not None:
            records.append({
                'date': date,
                'fed_rate': clean_numeric_value(rate_upper)
            })
    
    df = pd.DataFrame(records)
    
    # Удаление дубликатов (берем последнее значение для каждой даты)
    df = df.sort_values('date')
    df = df.drop_duplicates(subset=['date'], keep='last')
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'fed_rate']]


def load_silver_prices():
    """
    Загрузка цены серебра из silver_prices.csv
    """
    print("📊 Загрузка silver_prices.csv...")
    
    df = pd.read_csv(DATA_PATH + 'silver_prices.csv', dtype=str, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    
    # Поиск колонки с датой
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower()]
    if not date_cols:
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    value_col = [col for col in df.columns if col != date_col][0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'silver_price']
    
    df['date'] = df['date'].str.strip()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['silver_price'] = df['silver_price'].apply(clean_numeric_value)
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'silver_price']]


def load_usd_cny():
    """
    Загрузка курса USD/CNY из usd_cny.xlsx
    """
    print("📊 Загрузка usd_cny.xlsx...")
    
    # Читаем файл без заголовка
    df = pd.read_excel(DATA_PATH + 'usd_cny.xlsx', header=None)
    
    # Ищем строку-заголовок (ещё пропускаем служебные строки)
    # Просто берём первые две колонки
    if len(df.columns) >= 2:
        df = df[[0, 1]].copy()
        df.columns = ['date', 'usd_cny']
    else:
        print(f"   ⚠️  Недостаточно колонок")
        return pd.DataFrame(columns=['date', 'usd_cny'])
    
    # Удаляем строки с заголовками/метаданными (первые несколько строк)
    # Проверяем, какие строки содержат числовые значения во второй колонке
    df['usd_cny'] = pd.to_numeric(df['usd_cny'], errors='coerce')
    df = df.dropna(subset=['usd_cny'])
    
    # Преобразование даты (может быть в китайском формате)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'usd_cny']]


def load_inflation_cpi():
    """
    Загрузка инфляции CPI из inflation_cpi.xlsx
    """
    print("📊 Загрузка inflation_cpi.xlsx...")
    
    # Проверяем листы в файле
    xl = pd.ExcelFile(DATA_PATH + 'inflation_cpi.xlsx')
    
    # Ищем лист с данными
    sheet_name = None
    for s in xl.sheet_names:
        if 'data' in s.lower() or 'cpi' in s.lower():
            sheet_name = s
            break
    if sheet_name is None:
        sheet_name = xl.sheet_names[0]
    
    # Читаем файл
    df = pd.read_excel(DATA_PATH + 'inflation_cpi.xlsx', sheet_name=sheet_name)
    
    df.columns = df.columns.astype(str).str.strip()
    
    # Поиск колонок
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'дата' in col.lower() or 'period' in col.lower()]
    if not date_cols:
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    
    value_cols = [col for col in df.columns if col != date_col and ('cpi' in col.lower() or 'yoy' in col.lower() or '%' in col)]
    if not value_cols:
        value_cols = [col for col in df.columns if col != date_col]
    if not value_cols:
        print(f"   ⚠️  Не найдена колонка со значениями")
        return pd.DataFrame(columns=['date', 'inflation_cpi'])
    value_col = value_cols[0]
    
    df = df[[date_col, value_col]].copy()
    df.columns = ['date', 'inflation_cpi']
    
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['inflation_cpi'] = df['inflation_cpi'].apply(clean_numeric_value)
    
    df = df.dropna(subset=['date'])
    df = df.drop_duplicates()
    
    print(f"   ✓ Загружено {len(df)} записей")
    
    return df[['date', 'inflation_cpi']]


def merge_all_datasets(datasets):
    """
    Объединение всех датасетов по дате.
    Используем outer join для сохранения всех дат, но для корреляций будем использовать только общие даты.
    """
    print("\n🔗 Объединение всех источников...")
    
    # Начинаем с первого датасета
    result = datasets[0]
    
    # Последовательно объединяем остальные
    for i, df in enumerate(datasets[1:], 1):
        result = pd.merge(result, df, on='date', how='outer')
        print(f"   ✓ Объединено {i+1}/{len(datasets)} источников")
    
    # Сортировка по дате
    result = result.sort_values('date').reset_index(drop=True)
    
    # Приведение даты к формату YYYY-MM-DD
    result['date'] = result['date'].dt.strftime('%Y-%m-%d')
    
    print(f"\n✅ Итоговый датасет содержит {len(result)} строк и {len(result.columns)} колонок")
    print(f"   Диапазон дат: {result['date'].min()} - {result['date'].max()}")
    
    # Информация о пропусках
    print("\n📋 Пропущенные значения по колонкам:")
    for col in result.columns:
        if col != 'date':
            missing = result[col].isna().sum()
            pct = (missing / len(result)) * 100
            print(f"   {col}: {missing} ({pct:.1f}%)")
    
    return result


def calculate_gold_sma7(df):
    """
    Расчёт 7-дневной скользящей средней для цены золота.
    
    Метод: rolling window с окном 7 дней на основе фактических торгов золотом.
    Сначала выделяем чистый ряд золота, считаем SMA, затем сливаем обратно.
    """
    print("\n📈 Расчёт 7-дневной скользящей средней (SMA-7) для золота...")
    
    # Создаем копию
    df_main = df.copy()
    
    # 1. Выделяем подмножество только с ценами золота
    gold_subset = df_main[['date', 'gold_price']].dropna(subset=['gold_price']).copy()
    
    # Удаляем дубликаты по дате если есть
    gold_subset = gold_subset.drop_duplicates(subset=['date'])
    
    # 2. Сортируем по дате
    gold_subset['date'] = pd.to_datetime(gold_subset['date'], errors='coerce')
    gold_subset = gold_subset.sort_values('date')
    
    # 3. Считаем SMA по последовательным доступным значениям
    # min_periods=7 означает, что первые 6 значений будут NaN
    gold_subset['gold_sma_7'] = gold_subset['gold_price'].rolling(window=7, min_periods=7).mean()
    
    # 4. Подготовка к слиянию
    gold_subset['date'] = gold_subset['date'].dt.strftime('%Y-%m-%d')
    
    # 5. Объединяем с исходным датасетом
    # (удаляем старую колонку gold_sma_7 если она вдруг есть)
    if 'gold_sma_7' in df_main.columns:
        df_main = df_main.drop(columns=['gold_sma_7'])
    
    result = pd.merge(df_main, gold_subset[['date', 'gold_sma_7']], on='date', how='left')
    
    non_nan_count = result['gold_sma_7'].notna().sum()
    print(f"   ✓ Рассчитано {non_nan_count} значений SMA-7")
    print(f"   ✓ Первые 6 торговых дней золота = NaN")
    
    return result


def calculate_correlation(df):
    """
    Вычисление корреляции Пирсона между gold_sma_7 и dxy.
    
    Используем только те строки, где оба значения не NaN.
    """
    print("\n🔢 Вычисление корреляции Пирсона между gold_sma_7 и dxy...")
    
    # Фильтруем только строки где оба значения присутствуют
    df_corr = df[['gold_sma_7', 'dxy']].dropna()
    
    print(f"   ✓ Используется {len(df_corr)} пар значений для расчёта")
    
    # Вычисление корреляции Пирсона
    correlation = df_corr['gold_sma_7'].corr(df_corr['dxy'])
    
    # Округление до 4 знаков
    correlation_rounded = round(correlation, 4)
    
    print(f"\n{'='*60}")
    print(f"🎯 ОТВЕТ: Pearson correlation = {correlation_rounded}")
    print(f"{'='*60}\n")
    
    return correlation_rounded


def main():
    """
    Главная функция - выполнение всех шагов обработки
    """
    print("="*60)
    print("FinOlimp Data Science - Обработка данных для прогноза золота")
    print("="*60)
    print()
    
    # Шаг 1: Загрузка всех файлов
    print("📂 ШАГ 1: Загрузка всех источников данных\n")
    
    datasets = [
        load_gold_prices(),
        load_dxy_index(),
        load_treasury_10y(),
        load_vix_index(),
        load_sp500(),
        load_oil_brent(),
        load_fed_rate(),
        load_silver_prices(),
        load_usd_cny(),
        load_inflation_cpi()
    ]
    
    # Шаг 2: Объединение данных
    print("\n" + "="*60)
    print("📂 ШАГ 2: Объединение данных")
    print("="*60)
    
    final_dataset = merge_all_datasets(datasets)
    
    # Шаг 3: Расчёт SMA-7
    print("\n" + "="*60)
    print("📂 ШАГ 3: Расчёт скользящей средней")
    print("="*60)
    
    final_dataset = calculate_gold_sma7(final_dataset)
    
    # Шаг 4: Обработка оставшихся пропусков
    # Для макро-индексов (CPI, Fed Rate) используем forward fill
    # Для временных рядов цен - линейная интерполяция (осторожно)
    print("\n" + "="*60)
    print("📂 ШАГ 4: Обработка пропусков")
    print("="*60)
    print("\n⚠️  Пропуски оставлены как есть для корректного расчёта корреляции")
    print("   (используются только полные пары значений)")
    
    # Шаг 5: Расчёт корреляции
    print("\n" + "="*60)
    print("📂 ШАГ 5: Вычисление корреляции Пирсона")
    print("="*60)
    
    correlation = calculate_correlation(final_dataset)
    
    # Шаг 6: Сохранение результата
    print("\n" + "="*60)
    print("📂 ШАГ 6: Сохранение результатов")
    print("="*60)
    print()
    
    output_file = 'final_dataset.csv'
    final_dataset.to_csv(output_file, index=False, encoding='utf-8')
    print(f"✅ Итоговый датасет сохранён: {output_file}")
    
    # Вывод итоговой информации
    print("\n" + "="*60)
    print("📊 ИТОГОВАЯ СТАТИСТИКА")
    print("="*60)
    print(f"Всего строк в датасете: {len(final_dataset)}")
    print(f"Всего колонок: {len(final_dataset.columns)}")
    print(f"Колонки: {', '.join(final_dataset.columns)}")
    print(f"\n🎯 Корреляция Пирсона (gold_sma_7 vs dxy): {correlation}")
    print("="*60)
    
    # Вывод первых и последних строк
    print("\n📄 Первые 5 строк датасета:")
    print(final_dataset.head().to_string())
    
    print("\n📄 Последние 5 строк датасета:")
    print(final_dataset.tail().to_string())
    
    return correlation


if __name__ == "__main__":
    correlation_result = main()
    
    print("\n" + "="*60)
    print("✅ ОБРАБОТКА ЗАВЕРШЕНА")
    print("="*60)
    print(f"\n📝 Результаты:")
    print(f"   1. Код: final_stage.py (этот файл)")
    print(f"   2. Датасет: final_dataset.csv")
    print(f"   3. Корреляция: {correlation_result}")
    print(f"\n💡 Следующие шаги:")
    print(f"   - Проверьте файл final_dataset.csv")
    print(f"   - Используйте correlation = {correlation_result} для формы")
    print(f"   - Создайте README.txt с описанием")
    print("="*60)
