"""Модульные тесты пайплайна лабораторной работы.

Проверяется:
- ядро дифференциальной эволюции DifferentialEvolution;
- генерация датасета и расчёт временных признаков без утечки из будущего;
- декодирование вектора гиперпараметров;
- обучение и расчёт RMSE модели SalesModel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Добавляем корень проекта в sys.path, чтобы тесты можно было запускать
# как через "python -m pytest", так и просто командой "pytest" из корня.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.de_core import DifferentialEvolution
from src.model import SalesModel
from src.utils import (
    FEATURE_COLUMNS,
    RAW_COLUMNS,
    TARGET_COLUMN,
    add_time_features,
    decode_vector,
    generate_sales_dataset,
    load_sales_dataset,
)


# ---------------------------------------------------------------------------
# Вспомогательные функции для тестов
# ---------------------------------------------------------------------------


def _shifted_sphere(vector: np.ndarray) -> float:
    """Тестовая функция с единственным минимумом 0 в точке [3, -2, 1.5]."""
    target = np.array([3.0, -2.0, 1.5], dtype=float)
    difference = vector - target
    return float(np.dot(difference, difference))


def _origin_sphere(vector: np.ndarray) -> float:
    """Простая сфера с минимумом 0 в начале координат."""
    return float(np.dot(vector, vector))


def _make_single_series_frame(n_days: int = 15) -> pd.DataFrame:
    """Создаёт одну временную серию с продажами 1, 2, ..., n_days."""
    dates = pd.date_range(start="2023-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "store_id": np.ones(n_days, dtype=np.int64),
            "item_id": np.ones(n_days, dtype=np.int64),
            "price": np.full(n_days, 100.0, dtype=float),
            "is_promo": np.zeros(n_days, dtype=np.int64),
            "sales": np.arange(1, n_days + 1, dtype=np.int64),
        }
    )


# ---------------------------------------------------------------------------
# Тесты DifferentialEvolution
# ---------------------------------------------------------------------------


def test_de_finds_known_minimum_of_shifted_sphere() -> None:
    """DE должна находить известный минимум тестовой функции."""
    bounds = [(-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)]

    optimizer = DifferentialEvolution(
        objective=_shifted_sphere,
        bounds=bounds,
        pop_size=30,
        F=0.6,
        CR=0.8,
        max_iter=100,
        seed=42,
    )

    best_vector, best_fitness = optimizer.run()

    assert best_fitness < 1e-6
    np.testing.assert_allclose(best_vector, [3.0, -2.0, 1.5], atol=1e-2, rtol=0.0)
    assert np.all(best_vector >= optimizer.lower)
    assert np.all(best_vector <= optimizer.upper)


def test_de_history_is_monotone_and_evaluation_count_is_correct() -> None:
    """История лучшего значения не ухудшается, число оценок соответствует схеме."""
    pop_size = 10
    max_iter = 10

    optimizer = DifferentialEvolution(
        objective=_origin_sphere,
        bounds=[(-5.0, 5.0)] * 4,
        pop_size=pop_size,
        F=0.6,
        CR=0.8,
        max_iter=max_iter,
        seed=42,
    )

    best_vector, best_fitness = optimizer.run()

    assert len(optimizer.history) == max_iter
    assert optimizer.n_evaluations == pop_size * (max_iter + 1)
    assert best_fitness == pytest.approx(optimizer.history[-1])
    assert best_fitness == pytest.approx(optimizer.best_fitness)
    assert best_vector.shape == (4,)

    for previous, current in zip(optimizer.history, optimizer.history[1:]):
        assert current <= previous + 1e-12

    assert np.all(best_vector >= -5.0)
    assert np.all(best_vector <= 5.0)


def test_de_is_reproducible_with_fixed_seed() -> None:
    """При одинаковом seed два запуска дают одинаковый результат."""
    common_parameters = {
        "objective": _shifted_sphere,
        "bounds": [(-5.0, 5.0)] * 3,
        "pop_size": 12,
        "F": 0.5,
        "CR": 0.9,
        "max_iter": 25,
        "seed": 123,
    }

    first_optimizer = DifferentialEvolution(**common_parameters)
    second_optimizer = DifferentialEvolution(**common_parameters)

    first_vector, first_fitness = first_optimizer.run()
    second_vector, second_fitness = second_optimizer.run()

    np.testing.assert_array_equal(first_vector, second_vector)
    assert first_fitness == second_fitness
    assert first_optimizer.history == second_optimizer.history


def test_de_rejects_too_small_population() -> None:
    """Для схемы rand/1 популяция из трёх особей недостаточна."""
    with pytest.raises(ValueError):
        DifferentialEvolution(
            objective=_origin_sphere,
            bounds=[(-1.0, 1.0)] * 2,
            pop_size=3,
            F=0.6,
            CR=0.8,
            max_iter=5,
            seed=42,
        )


# ---------------------------------------------------------------------------
# Тесты генерации датасета и временных признаков
# ---------------------------------------------------------------------------


def test_dataset_generation_and_features_have_no_missing_values(tmp_path: Path) -> None:
    """Скрипт создаёт CSV, а признаки после удаления неполных дней без пропусков."""
    csv_path = tmp_path / "sales_data.csv"

    raw_dataset = generate_sales_dataset(
        csv_path,
        seed=42,
        n_stores=2,
        n_items=3,
        n_days=30,
    )

    # Файл должен существовать и содержать нужные колонки.
    assert csv_path.exists()
    assert list(raw_dataset.columns) == RAW_COLUMNS
    assert len(raw_dataset) == 2 * 3 * 30

    # Повторная загрузка из CSV должна дать те же данные.
    loaded_dataset = load_sales_dataset(csv_path)
    assert list(loaded_dataset.columns) == RAW_COLUMNS
    assert len(loaded_dataset) == len(raw_dataset)
    pd.testing.assert_frame_equal(raw_dataset, loaded_dataset, check_dtype=True)

    featured_dataset = add_time_features(raw_dataset)

    # Первые 7 дней по каждой из 2*3=6 серий удаляются: 180 - 42 = 138 строк.
    expected_rows = 2 * 3 * 30 - 2 * 3 * 7
    assert len(featured_dataset) == expected_rows

    for column in FEATURE_COLUMNS:
        assert column in featured_dataset.columns

    assert int(featured_dataset[FEATURE_COLUMNS].isna().sum().sum()) == 0
    assert int(featured_dataset[TARGET_COLUMN].isna().sum()) == 0
    assert featured_dataset["date"].is_monotonic_increasing


def test_lags_and_rolling_mean_use_only_past_sales() -> None:
    """Проверяем точные значения лагов и отсутствие утечки из текущего/будущего."""
    raw = _make_single_series_frame(n_days=15)
    features = add_time_features(raw, drop_missing=False)

    # У первого дня нет истории.
    assert np.isnan(features.loc[0, "sales_lag_1"])
    assert np.isnan(features.loc[0, "sales_lag_7"])
    assert np.isnan(features.loc[0, "sales_roll_mean_7"])

    # На шестом индексе (7-й день) ещё недостаточно данных для среднего за 7 дней.
    assert np.isnan(features.loc[6, "sales_roll_mean_7"])

    # В восьмой день (индекс 7, продажи=8) доступны все признаки.
    # Вчерашние продажи - это 7, неделю назад - 1.
    assert features.loc[7, "sales_lag_1"] == pytest.approx(7.0)
    assert features.loc[7, "sales_lag_7"] == pytest.approx(1.0)

    # Среднее за семь предыдущих дней: (1+2+3+4+5+6+7)/7 = 4.0.
    # Текущий день с продажами 8 в среднее не входит.
    assert features.loc[7, "sales_roll_mean_7"] == pytest.approx(4.0)

    # Календарные признаки для 2023-01-08 (воскресенье).
    assert features.loc[7, "day_of_week"] == 6
    assert features.loc[7, "is_weekend"] == 1
    assert features.loc[7, "month"] == 1

    # Если изменить продажи текущего и всех будущих дней, признаки для 8-го дня
    # не должны измениться: они зависят только от прошлых наблюдений.
    changed_raw = raw.copy()
    changed_raw.loc[7:, "sales"] = 999_999
    changed_features = add_time_features(changed_raw, drop_missing=False)

    np.testing.assert_allclose(
        features.loc[7, FEATURE_COLUMNS].to_numpy(dtype=float),
        changed_features.loc[7, FEATURE_COLUMNS].to_numpy(dtype=float),
    )


# ---------------------------------------------------------------------------
# Тест декодирования гиперпараметров
# ---------------------------------------------------------------------------


def test_decode_vector_clips_bounds_and_rounds_integers() -> None:
    """decode_vector обрезает значения по границам и округляет целые параметры."""
    search_space = {
        "num_leaves": {"type": "int", "low": 15, "high": 127},
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.30},
        "min_child_samples": {"type": "int", "low": 5, "high": 80},
        "max_depth": {"type": "int", "low": 3, "high": 12},
    }

    decoded = decode_vector([10.9, 0.5, 200.2, 7.6], search_space)

    assert decoded["num_leaves"] == 15          # обрезано снизу и округлено
    assert decoded["learning_rate"] == pytest.approx(0.30)  # обрезано сверху
    assert decoded["min_child_samples"] == 80   # обрезано сверху
    assert decoded["max_depth"] == 8            # округлено до целого

    # Проверяем и нижние границы.
    decoded_low = decode_vector([-100.0, -5.0, -100.0, 1.2], search_space)
    assert decoded_low["num_leaves"] == 15
    assert decoded_low["learning_rate"] == pytest.approx(0.01)
    assert decoded_low["min_child_samples"] == 5
    assert decoded_low["max_depth"] == 3


# ---------------------------------------------------------------------------
# Тесты SalesModel
# ---------------------------------------------------------------------------


def test_sales_model_trains_predicts_and_calculates_rmse() -> None:
    """SalesModel обучается на синтетике, прогнозирует и верно считает RMSE."""
    rng = np.random.default_rng(42)
    n_samples = 400

    x_values = rng.normal(size=(n_samples, 3))
    y_values = (
        3.0 * x_values[:, 0]
        - 2.0 * x_values[:, 1]
        + 0.5 * x_values[:, 2]
        + rng.normal(scale=0.2, size=n_samples)
    )

    features = pd.DataFrame(x_values, columns=["feature_1", "feature_2", "feature_3"])
    target = pd.Series(y_values, name="target")

    split_index = 320
    X_train = features.iloc[:split_index]
    X_test = features.iloc[split_index:]
    y_train = target.iloc[:split_index]
    y_test = target.iloc[split_index:]

    model = SalesModel(
        {
            "n_estimators": 30,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_child_samples": 5,
            "random_state": 42,
            "verbose": -1,
        }
    )
    returned_model = model.fit(X_train, y_train)

    # fit должен возвращать сам объект модели для цепочек вызовов.
    assert returned_model is model

    predictions = model.predict(X_test)
    assert predictions.shape == (n_samples - split_index,)
    assert np.all(np.isfinite(predictions))

    rmse = model.rmse(X_test, y_test)
    expected_rmse = float(
        np.sqrt(np.mean((y_test.to_numpy() - predictions) ** 2))
    )

    assert rmse == pytest.approx(expected_rmse, rel=1e-12, abs=1e-12)
    assert np.isfinite(rmse)
    assert rmse > 0.0
    assert rmse < 10.0


def test_sales_model_predict_before_fit_raises_error() -> None:
    """До обучения модель должна выдавать понятную ошибку при predict."""
    model = SalesModel(
        {
            "n_estimators": 5,
            "random_state": 42,
            "verbose": -1,
        }
    )

    X = pd.DataFrame({"feature_1": [1.0, 2.0]})

    with pytest.raises(RuntimeError):
        model.predict(X)