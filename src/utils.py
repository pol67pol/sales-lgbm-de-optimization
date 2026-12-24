"""Генерация датасета продаж, временные признаки и обёртки оптимизации.

Модуль содержит:
- генерацию и загрузку датасета продаж;
- расчёт временных признаков без утечки из будущего;
- загрузку YAML-конфига и декодирование вектора гиперпараметров;
- обёртки run_de, run_grid, run_random для сравнения методов оптимизации.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit

# Импорты работают и при запуске как пакет (python -m src.utils, cli.py),
# и при прямом запуске файла (python src/utils.py).
try:
    from .de_core import DifferentialEvolution
    from .model import SalesModel
except ImportError:  # pragma: no cover - запасной путь для прямого запуска
    from de_core import DifferentialEvolution
    from model import SalesModel


# Корень проекта: родитель папки src, в которой лежит этот файл.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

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


# ============================================================================
# ЧАСТЬ 1. ГЕНЕРАЦИЯ ДАТАСЕТА И ВРЕМЕННЫЕ ПРИЗНАКИ (Этап 2)
# ============================================================================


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

    # День недели: 0 - понедельник, 6 - воскресенье.
    day_of_week = grid["date"].dt.day_of_week.to_numpy(dtype=np.int64)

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

    # Итоговые продажи - целые неотрицательные числа.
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
    # внутри даты - по магазину и товару.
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
    data["day_of_week"] = data["date"].dt.day_of_week.astype(np.int64)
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


# ============================================================================
# ЧАСТЬ 2. КОНФИГ, ДЕКОДИРОВАНИЕ И ОБЁРТКИ ОПТИМИЗАЦИИ (Этап 4)
# ============================================================================


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Загружает YAML-конфигурацию и возвращает её как словарь Python."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Конфигурация должна быть YAML-словарём верхнего уровня."
        )
    return config


def resolve_project_path(path_value: str | Path) -> Path:
    """Превращает относительный путь из конфига в абсолютный путь проекта."""
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def decode_vector(
    vector: np.ndarray | list[float] | tuple[float, ...],
    search_space: dict[str, dict[str, Any]],
) -> dict[str, int | float]:
    """Превращает вещественный вектор DE в словарь гиперпараметров.

    Для каждого параметра из search_space выполняется:
    1. Обрезка значения в границы [low, high].
    2. Если type == "int", значение округляется до ближайшего целого
       и дополнительно ограничивается целыми границами.
    3. Если type == "float", значение остаётся вещественным.

    Порядок параметров в векторе совпадает с порядком ключей search_space.
    """
    values = np.asarray(vector, dtype=float)
    if values.ndim != 1:
        raise ValueError("Вектор гиперпараметров должен быть одномерным.")

    parameter_names = list(search_space.keys())
    if values.size != len(parameter_names):
        raise ValueError(
            f"Размерность вектора ({values.size}) не совпадает с числом "
            f"параметров в search_space ({len(parameter_names)})."
        )

    decoded: dict[str, int | float] = {}

    for name, raw_value in zip(parameter_names, values):
        spec = search_space[name]
        value_type = str(spec["type"]).lower()
        low = float(spec["low"])
        high = float(spec["high"])

        # Обрезка в границы [L, U].
        clipped = float(np.clip(float(raw_value), low, high))

        if value_type == "int":
            # Для целого параметра округляем до ближайшего целого.
            rounded = int(np.rint(clipped))
            # Дополнительно гарантируем, что округлённое значение не вышло
            # за целые границы допустимого диапазона.
            lower_integer = int(np.ceil(low))
            upper_integer = int(np.floor(high))
            decoded[name] = int(np.clip(rounded, lower_integer, upper_integer))
        elif value_type == "float":
            decoded[name] = float(clipped)
        else:
            raise ValueError(
                f"Неизвестный тип параметра '{name}': {value_type!r}. "
                "Ожидается 'int' или 'float'."
            )

    return decoded


def prepare_train_test_data(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Готовит хронологическое разбиение train/test без перемешивания.

    Возвращает (X_train, X_test, y_train, y_test).
    Модель использует ровно шесть временных признаков из FEATURE_COLUMNS.
    Последние (1 - train_size) строк, отсортированных по дате, образуют тест.
    """
    paths_config = config["paths"]
    data_path = resolve_project_path(paths_config["data_path"])

    dataset_config = config.get("dataset", {})
    seed = int(dataset_config.get("seed", 42))
    train_size = float(dataset_config.get("train_size", 0.8))

    if not 0.0 < train_size < 1.0:
        raise ValueError("train_size должен быть числом между 0 и 1.")

    # При первом запуске датасет создаётся автоматически, иначе загружается.
    raw_dataset = load_or_generate_sales_dataset(data_path, seed=seed)

    # Расчёт признаков и удаление первых неполных дней.
    featured_dataset = add_time_features(raw_dataset)

    split_index = int(len(featured_dataset) * train_size)
    if split_index <= 0 or split_index >= len(featured_dataset):
        raise ValueError("После разбиения одна из выборок оказалась пустой.")

    train_part = featured_dataset.iloc[:split_index]
    test_part = featured_dataset.iloc[split_index:]

    X_train = train_part[FEATURE_COLUMNS].copy()
    X_test = test_part[FEATURE_COLUMNS].copy()
    y_train = train_part[TARGET_COLUMN].copy()
    y_test = test_part[TARGET_COLUMN].copy()

    return X_train, X_test, y_train, y_test


def _get_cv_splits(config: dict[str, Any]) -> int:
    """Возвращает число блоков временной кросс-валидации из конфига."""
    evaluation_config = config.get("evaluation", {})
    cv_splits = int(evaluation_config.get("cv_splits", 3))
    if cv_splits < 2:
        raise ValueError("Для TimeSeriesSplit нужно cv_splits >= 2.")
    return cv_splits


def _rmse_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет RMSE как положительную величину ошибки."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _cross_validation_rmse(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int,
) -> float:
    """Считает средний RMSE по фолдам TimeSeriesSplit для набора параметров."""
    splitter = TimeSeriesSplit(n_splits=cv_splits)
    scores: list[float] = []

    for fold_train_index, fold_valid_index in splitter.split(X_train):
        fold_model = SalesModel(params=params)
        fold_model.fit(
            X_train.iloc[fold_train_index],
            y_train.iloc[fold_train_index],
        )
        fold_rmse = fold_model.rmse(
            X_train.iloc[fold_valid_index],
            y_train.iloc[fold_valid_index],
        )
        scores.append(fold_rmse)

    return float(np.mean(scores))


def _normalize_best_params(
    raw_params: dict[str, Any],
    search_space: dict[str, dict[str, Any]],
) -> dict[str, int | float]:
    """Приводит лучшие параметры sklearn к обычным int/float для логов."""
    normalized: dict[str, int | float] = {}
    for name, value in raw_params.items():
        value_type = str(search_space[name]["type"]).lower()
        if value_type == "int":
            normalized[name] = int(value)
        else:
            normalized[name] = float(value)
    return normalized


def _history_from_search(search: GridSearchCV | RandomizedSearchCV) -> tuple[list[float], list[int]]:
    """Строит историю лучшего RMSE по кандидатам из cv_results_."""
    # mean_test_score отрицателен, так как scorer построен с greater_is_better=False.
    candidate_rmse = -np.asarray(search.cv_results_["mean_test_score"], dtype=float)
    best_so_far = np.minimum.accumulate(candidate_rmse)
    history = [float(value) for value in best_so_far]
    return history, [float(value) for value in candidate_rmse]


def run_de(config: dict[str, Any]) -> dict[str, Any]:
    """Оптимизирует гиперпараметры LightGBM методом DE/rand/1/bin.

    Целевая функция - средний RMSE по фолдам TimeSeriesSplit на обучающей
    части. DE минимизирует его напрямую. После оптимизации лучшие параметры
    один раз переобучаются на всей обучающей части для оценки на тесте.
    """
    de_config = config["de"]
    search_space = config["search_space"]
    fixed_params = dict(config["fixed_params"])
    cv_splits = _get_cv_splits(config)

    X_train, X_test, y_train, y_test = prepare_train_test_data(config)

    parameter_names = list(search_space.keys())
    bounds = [
        (float(search_space[name]["low"]), float(search_space[name]["high"]))
        for name in parameter_names
    ]

    def objective(vector: np.ndarray) -> float:
        """Целевая функция DE: средний CV RMSE для декодированных параметров."""
        candidate_params = decode_vector(vector, search_space)
        full_params = {**fixed_params, **candidate_params}
        return _cross_validation_rmse(full_params, X_train, y_train, cv_splits)

    optimizer = DifferentialEvolution(
        objective=objective,
        bounds=bounds,
        pop_size=int(de_config["pop_size"]),
        F=float(de_config["F"]),
        CR=float(de_config["CR"]),
        max_iter=int(de_config["max_iter"]),
        seed=int(de_config["seed"]),
    )

    start_time = time.perf_counter()
    best_vector, best_cv_rmse = optimizer.run()

    best_params = decode_vector(best_vector, search_space)
    full_best_params = {**fixed_params, **best_params}

    # Финальное переобучение на всей обучающей части (ещё одна обученная модель).
    final_model = SalesModel(params=full_best_params)
    final_model.fit(X_train, y_train)
    train_rmse = final_model.rmse(X_train, y_train)
    test_rmse = final_model.rmse(X_test, y_test)

    elapsed_seconds = time.perf_counter() - start_time

    # Каждый вызов objective обучает cv_splits моделей.
    n_models = optimizer.n_evaluations * cv_splits + 1
    n_candidates = optimizer.n_evaluations

    # Номера поколений 1..max_iter; к концу g-го поколения оценено
    # pop_size * (g + 1) кандидатов (включая начальную популяцию).
    history_model_counts = [
        optimizer.pop_size * (generation + 1) * cv_splits
        for generation in range(1, optimizer.max_iter + 1)
    ]

    return {
        "method": "de",
        "display_name": "DE (rand/1/bin)",
        "best_params": best_params,
        "cv_rmse": float(best_cv_rmse),
        "train_rmse": float(train_rmse),
        "test_rmse": float(test_rmse),
        "history": [float(value) for value in optimizer.history],
        "history_model_counts": history_model_counts,
        "n_models": int(n_models),
        "n_candidates": int(n_candidates),
        "elapsed_sec": float(elapsed_seconds),
    }


def run_grid(config: dict[str, Any]) -> dict[str, Any]:
    """Подбирает гиперпараметры LightGBM через GridSearchCV.

    Используется та же временная кросс-валидация TimeSeriesSplit и тот же
    RMSE, что и для DE. После поиска лучшая модель уже переобучена на всей
    обучающей части (refit=True), поэтому отдельное обучение не требуется.
    """
    grid_config = config["grid"]
    search_space = config["search_space"]
    fixed_params = dict(config["fixed_params"])
    cv_splits = _get_cv_splits(config)

    X_train, X_test, y_train, y_test = prepare_train_test_data(config)

    # make_scorer с greater_is_better=False возвращает -RMSE,
    # чтобы sklearn мог максимизировать качество.
    negative_rmse_scorer = make_scorer(_rmse_error, greater_is_better=False)

    search = GridSearchCV(
        estimator=LGBMRegressor(**fixed_params),
        param_grid=dict(grid_config["param_grid"]),
        scoring=negative_rmse_scorer,
        cv=TimeSeriesSplit(n_splits=cv_splits),
        n_jobs=int(grid_config.get("n_jobs", 1)),
        refit=True,
        return_train_score=False,
    )

    start_time = time.perf_counter()
    search.fit(X_train, y_train)

    best_cv_rmse = -float(search.best_score_)
    best_params = _normalize_best_params(search.best_params_, search_space)

    # best_estimator_ - лучшая модель, переобученная на всей обучающей части.
    best_estimator = search.best_estimator_
    train_predictions = best_estimator.predict(X_train)
    test_predictions = best_estimator.predict(X_test)
    train_rmse = _rmse_error(y_train.to_numpy(), train_predictions)
    test_rmse = _rmse_error(y_test.to_numpy(), test_predictions)

    elapsed_seconds = time.perf_counter() - start_time

    history, candidate_scores = _history_from_search(search)
    n_candidates = len(candidate_scores)
    n_models = n_candidates * cv_splits + 1  # +1 финальный refit
    history_model_counts = [cv_splits * (index + 1) for index in range(n_candidates)]

    return {
        "method": "grid",
        "display_name": "GridSearchCV",
        "best_params": best_params,
        "cv_rmse": float(best_cv_rmse),
        "train_rmse": float(train_rmse),
        "test_rmse": float(test_rmse),
        "history": history,
        "candidate_scores": candidate_scores,
        "history_model_counts": history_model_counts,
        "n_models": int(n_models),
        "n_candidates": int(n_candidates),
        "elapsed_sec": float(elapsed_seconds),
    }


def run_random(config: dict[str, Any]) -> dict[str, Any]:
    """Подбирает гиперпараметры LightGBM через RandomizedSearchCV.

    Используется та же временная кросс-валидация TimeSeriesSplit и тот же
    RMSE, что и для DE и GridSearchCV.
    """
    random_config = config["random"]
    search_space = config["search_space"]
    fixed_params = dict(config["fixed_params"])
    cv_splits = _get_cv_splits(config)

    X_train, X_test, y_train, y_test = prepare_train_test_data(config)

    negative_rmse_scorer = make_scorer(_rmse_error, greater_is_better=False)

    search = RandomizedSearchCV(
        estimator=LGBMRegressor(**fixed_params),
        param_distributions=dict(random_config["param_distributions"]),
        n_iter=int(random_config["n_iter"]),
        scoring=negative_rmse_scorer,
        cv=TimeSeriesSplit(n_splits=cv_splits),
        random_state=int(random_config.get("random_state", 42)),
        n_jobs=int(random_config.get("n_jobs", 1)),
        refit=True,
        return_train_score=False,
    )

    start_time = time.perf_counter()
    search.fit(X_train, y_train)

    best_cv_rmse = -float(search.best_score_)
    best_params = _normalize_best_params(search.best_params_, search_space)

    best_estimator = search.best_estimator_
    train_predictions = best_estimator.predict(X_train)
    test_predictions = best_estimator.predict(X_test)
    train_rmse = _rmse_error(y_train.to_numpy(), train_predictions)
    test_rmse = _rmse_error(y_test.to_numpy(), test_predictions)

    elapsed_seconds = time.perf_counter() - start_time

    history, candidate_scores = _history_from_search(search)
    n_candidates = len(candidate_scores)
    n_models = n_candidates * cv_splits + 1  # +1 финальный refit
    history_model_counts = [cv_splits * (index + 1) for index in range(n_candidates)]

    return {
        "method": "random",
        "display_name": "RandomizedSearchCV",
        "best_params": best_params,
        "cv_rmse": float(best_cv_rmse),
        "train_rmse": float(train_rmse),
        "test_rmse": float(test_rmse),
        "history": history,
        "candidate_scores": candidate_scores,
        "history_model_counts": history_model_counts,
        "n_models": int(n_models),
        "n_candidates": int(n_candidates),
        "elapsed_sec": float(elapsed_seconds),
    }


def main() -> None:
    """Создаёт датасет, рассчитывает признаки и печатает проверку."""
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "sales_data.csv"

    raw_dataset = generate_sales_dataset(data_path, seed=42)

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