"""Генерация датасета продаж и расчёт временных признаков.

Это первая часть модуля src.utils, которая используется на Этапе 2.
Функции оптимизации гиперпараметров будут добавлены в этот же файл на Этапе 4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Колонки исходной таблицы продаж в том порядке, в котором они сохраняются в CSV.
RAW_COLUMNS: list[str] = [
    "date",
    "store_id",
    "item_id",
    "price",
    "is_promo",
    "sales",
]

# Временные признаки, которые будут подаваться модели.
# Их ровно шесть, как зафиксировано в постановке задачи.
TIME_FEATURE_COLUMNS: list[str] = [
    "day_of_week",
    "is_weekend",
    "month",
    "sales_lag_1",
    "sales_lag_7",
    "sales_roll_mean_7",
]

# Короткий псевдоним для списка признаков.
FEATURE_COLUMNS = TIME_FEATURE_COLUMNS

# Название целевой переменной, которую прогнозируем.
TARGET_COLUMN = "sales"


def generate_sales_dataset(
    output_path: str | Path,
    seed: int = 42,
    n_stores: int = 5,
    n_items: int = 20,
    start_date: str = "2023-01-01",
    n_days: int = 365,
) -> pd.DataFrame:
    """Генерирует реалистичный дневной ряд продаж и сохраняет его в CSV.

    Параметры
    ---------
    output_path:
        Путь к CSV-файлу, например data/sales_data.csv.
        Родительская папка создаётся автоматически.
    seed:
        Зерно генератора случайных чисел. При seed=42 датасет воспроизводим.
    n_stores:
        Количество магазинов. Магазины получают номера от 1 до n_stores.
    n_items:
        Количество товаров. Товары получают номера от 1 до n_items.
    start_date:
        Первая дата временного ряда в формате YYYY-MM-DD.
    n_days:
        Количество календарных дней ряда.

    Возвращает
    ----------
    pd.DataFrame
        Таблица с колонками date, store_id, item_id, price, is_promo, sales.
        Она же записывается в файл output_path.
    """
    if n_stores < 1 or n_items < 1 or n_days < 1:
        raise ValueError(
            "Количество магазинов, товаров и дней должно быть положительным."
        )

    # Отдельный генератор случайных чисел с фиксированным seed.
    # Он не зависит от глобального состояния numpy.random.
    rng = np.random.default_rng(seed)

    # Календарь: n_days последовательных дней, начиная с start_date.
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # Формируем все комбинации "дата + магазин + товар".
    # Это даёт ровно n_days * n_stores * n_items строк.
    grid = pd.MultiIndex.from_product(
        [dates, range(1, n_stores + 1), range(1, n_items + 1)],
        names=["date", "store_id", "item_id"],
    ).to_frame(index=False)

    n_rows = len(grid)

    # Индексы магазинов и товаров для удобного доступа к массивам параметров.
    store_index = grid["store_id"].to_numpy(dtype=np.int64) - 1
    item_index = grid["item_id"].to_numpy(dtype=np.int64) - 1

    # Индивидуальные множители магазинов: одни магазины в среднем продают больше.
    store_demand_factor = rng.uniform(0.88, 1.12, size=n_stores)
    store_price_factor = rng.uniform(0.94, 1.06, size=n_stores)

    # Индивидуальные параметры товаров.
    item_base_demand = rng.uniform(25.0, 85.0, size=n_items)
    item_base_price = rng.uniform(80.0, 450.0, size=n_items)
    item_elasticity = rng.uniform(1.1, 1.9, size=n_items)

    # День недели: 0 — понедельник, 6 — воскресенье.
    day_of_week = grid["date"].dt.dayofweek.to_numpy(dtype=np.int64)

    # Множители спроса по дням недели.
    # В пятницу, субботу и воскресенье продажи выше.
    weekday_factor = np.array(
        [0.92, 0.94, 0.97, 1.00, 1.12, 1.28, 1.20],
        dtype=float,
    )

    # Помесячные коэффициенты сезонности (январь ... декабрь).
    # В декабре спрос выше из-за предпраздничного периода.
    month_factor = np.array(
        [0.92, 0.90, 0.96, 0.98, 1.00, 0.97, 0.93, 0.95, 0.98, 1.02, 1.12, 1.30],
        dtype=float,
    )
    month_index = grid["date"].dt.month.to_numpy(dtype=np.int64) - 1

    # Вероятность акции немного выше в выходные дни.
    promo_probability = np.where(day_of_week >= 5, 0.18, 0.10)
    is_promo = (rng.random(n_rows) < promo_probability).astype(np.int64)

    # Обычная цена товара в конкретном магазине.
    reference_price = item_base_price[item_index] * store_price_factor[store_index]

    # Небольшое ежедневное колебание цены и скидка для акционных дней.
    daily_price_noise = np.clip(
        rng.normal(loc=1.0, scale=0.02, size=n_rows),
        0.94,
        1.06,
    )
    promo_discount = rng.uniform(0.75, 0.90, size=n_rows)

    price = reference_price * daily_price_noise
    price = np.where(is_promo == 1, price * promo_discount, price)
    price = np.round(price, 2)

    # Влияние цены: чем выше цена относительно обычной, тем ниже спрос.
    relative_price = price / reference_price
    price_effect = relative_price ** (-item_elasticity[item_index])

    # Дополнительный эффект акции помимо скидки: реклама, выкладка и т. п.
    promo_uplift = np.where(is_promo == 1, 1.15, 1.0)

    # Небольшой линейный тренд роста продаж в течение года.
    day_position = (grid["date"] - dates[0]).dt.days.to_numpy(dtype=float)
    trend = 1.0 + 0.08 * day_position / max(n_days - 1, 1)

    # Базовый ожидаемый спрос для каждого сочетания магазина и товара.
    base_demand = item_base_demand[item_index] * store_demand_factor[store_index]

    # Ожидаемые продажи с учётом всех факторов.
    expected_sales = (
        base_demand
        * weekday_factor[day_of_week]
        * month_factor[month_index]
        * price_effect
        * promo_uplift
        * trend
    )

    # Реалистичный мультипликативный шум.
    # Логнормальное распределение всегда положительно,
    # а поправка -0.5 * sigma^2 делает его среднее близким к единице.
    noise_sigma = 0.10
    noise = rng.lognormal(
        mean=-0.5 * noise_sigma**2,
        sigma=noise_sigma,
        size=n_rows,
    )

    # Итоговые продажи — целые неотрицательные числа.
    sales = np.rint(expected_sales * noise).astype(np.int64)
    sales = np.maximum(sales, 0)

    # Собираем итоговую таблицу в нужном порядке колонок.
    dataset = grid.copy()
    dataset["price"] = price
    dataset["is_promo"] = is_promo
    dataset["sales"] = sales
    dataset = dataset[RAW_COLUMNS]

    # Создаём папку для файла, если её ещё нет, и сохраняем CSV.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False, date_format="%Y-%m-%d")

    return dataset


def load_sales_dataset(data_path: str | Path) -> pd.DataFrame:
    """Загружает CSV с продажами, проверяет колонки и сортирует по дате."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {data_path}")

    dataset = pd.read_csv(data_path, parse_dates=["date"])

    missing_columns = [column for column in RAW_COLUMNS if column not in dataset.columns]
    if missing_columns:
        raise ValueError(
            "В файле отсутствуют обязательные колонки: "
            + ", ".join(missing_columns)
        )

    dataset = dataset[RAW_COLUMNS].copy()
    dataset["store_id"] = dataset["store_id"].astype(np.int64)
    dataset["item_id"] = dataset["item_id"].astype(np.int64)
    dataset["price"] = dataset["price"].astype(float)
    dataset["is_promo"] = dataset["is_promo"].astype(np.int64)
    dataset["sales"] = dataset["sales"].astype(np.int64)

    # Строгая хронологическая сортировка: сначала по дате,
    # внутри даты — по магазину и товару.
    dataset = dataset.sort_values(
        ["date", "store_id", "item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    return dataset


def load_or_generate_sales_dataset(
    data_path: str | Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Загружает существующий датасет или создаёт его при первом запуске."""
    data_path = Path(data_path)
    if data_path.exists():
        return load_sales_dataset(data_path)
    return generate_sales_dataset(data_path, seed=seed)


def add_time_features(
    dataset: pd.DataFrame,
    drop_missing: bool = True,
) -> pd.DataFrame:
    """Добавляет шесть временных признаков без утечки данных из будущего.

    Признаки рассчитываются отдельно для каждой пары (store_id, item_id)
    после сортировки наблюдений этой пары по дате.

    - sales_lag_1: продажи за вчера, shift(1);
    - sales_lag_7: продажи неделю назад, shift(7);
    - sales_roll_mean_7: среднее продаж за семь предыдущих дней,
      рассчитанное по ряду, сдвинутому на один день:
      shift(1).rolling(7).mean().

    Первые семь дней каждого товара в каждом магазине не имеют полной
    истории, поэтому при drop_missing=True эти строки удаляются.
    """
    missing_columns = [column for column in RAW_COLUMNS if column not in dataset.columns]
    if missing_columns:
        raise ValueError(
            "Для расчёта признаков не хватает колонок: "
            + ", ".join(missing_columns)
        )

    data = dataset.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["store_id"] = data["store_id"].astype(np.int64)
    data["item_id"] = data["item_id"].astype(np.int64)

    # Сортируем сначала по товару и магазину, затем по дате,
    # чтобы shift и rolling работали в правильном хронологическом порядке.
    data = data.sort_values(
        ["store_id", "item_id", "date"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Календарные признаки зависят только от даты и не используют продажи.
    data["day_of_week"] = data["date"].dt.dayofweek.astype(np.int64)
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(np.int64)
    data["month"] = data["date"].dt.month.astype(np.int64)

    # Группируем продажи по каждому товару в каждом магазине.
    grouped_sales = data.groupby(["store_id", "item_id"], sort=False)["sales"]

    # Лаг 1: продажи за предыдущий день.
    data["sales_lag_1"] = grouped_sales.shift(1)

    # Лаг 7: продажи за тот же день недели неделю назад.
    data["sales_lag_7"] = grouped_sales.shift(7)

    # Скользящее среднее за 7 дней.
    # Сначала обязательно сдвигаем ряд на 1 день, чтобы исключить
    # текущий день, и только потом считаем среднее предыдущих семи дней.
    data["sales_roll_mean_7"] = grouped_sales.transform(
        lambda sales: sales.shift(1).rolling(window=7, min_periods=7).mean()
    )

    # Удаляем только неполные начальные строки, где лаги ещё не определены.
    if drop_missing:
        data = data.dropna(
            subset=[*FEATURE_COLUMNS, TARGET_COLUMN]
        ).reset_index(drop=True)

    # Финальная строгая хронологическая сортировка по дате.
    # Внутри одной даты порядок фиксирован по магазину и товару.
    data = data.sort_values(
        ["date", "store_id", "item_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    return data


def main() -> None:
    """Создаёт датасет, рассчитывает признаки и печатает проверку."""
    # __file__ — путь к src/utils.py. Поднимаемся на два уровня вверх,
    # чтобы получить корень проекта независимо от текущей папки запуска.
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "sales_data.csv"

    # Генерируем и сохраняем исходный датасет с фиксированным seed=42.
    raw_dataset = generate_sales_dataset(data_path, seed=42)

    # Сразу проверяем расчёт признаков в памяти.
    featured_dataset = add_time_features(raw_dataset)
    missing_values = int(featured_dataset[FEATURE_COLUMNS].isna().sum().sum())

    print(f"Датасет сохранён: {data_path}")
    print(f"Строк в исходной таблице: {len(raw_dataset)}")
    print(f"Колонки исходной таблицы: {', '.join(raw_dataset.columns)}")
    print(
        "Период: "
        f"{raw_dataset['date'].min():%Y-%m-%d} — "
        f"{raw_dataset['date'].max():%Y-%m-%d}"
    )
    print(f"Строк после расчёта признаков и удаления неполных дней: {len(featured_dataset)}")
    print(f"Признаки: {', '.join(FEATURE_COLUMNS)}")
    print(f"Пропусков в признаках: {missing_values}")

    preview_columns = [
        "date",
        "store_id",
        "item_id",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]
    print("Первые 5 строк с рассчитанными признаками:")
    print(featured_dataset[preview_columns].head().to_string(index=False))

    if missing_values != 0:
        raise RuntimeError("В рассчитанных признаках обнаружены пропуски!")


if __name__ == "__main__":
    main()