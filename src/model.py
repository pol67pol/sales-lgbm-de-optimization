"""Класс SalesModel: обучение модели градиентного бустинга и расчёт RMSE."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error


class SalesModel:
    """Модель прогнозирования продаж на базе LightGBM.

    Класс инкапсулирует LGBMRegressor: хранит гиперпараметры, обучает модель
    и рассчитывает метрику RMSE (Root Mean Squared Error).

    Пример использования:
        model = SalesModel({"n_estimators": 100, "random_state": 42, "verbose": -1})
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        error = model.rmse(X_test, y_test)
    """

    def __init__(
        self,
        params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Создаёт модель с заданными гиперпараметрами.

        Параметры
        ---------
        params:
            Словарь гиперпараметров LGBMRegressor. Может быть None.
        **kwargs:
            Дополнительные гиперпараметры, переданные напрямую.
            Они имеют приоритет над значениями из params.
        """
        merged_params: dict[str, Any] = {}

        if params is not None:
            if not isinstance(params, Mapping):
                raise TypeError("params должен быть словарём гиперпараметров.")
            merged_params.update(params)

        merged_params.update(kwargs)

        # Сохраняем копию, чтобы внешние изменения словаря не влияли на модель.
        self.params: dict[str, Any] = merged_params.copy()

        # Создаём сам регрессор LightGBM с итоговыми гиперпараметрами.
        self.model = LGBMRegressor(**self.params)

        # Флаг, обучена ли модель. Нужен для понятной ошибки при раннем predict.
        self._is_fitted = False

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> "SalesModel":
        """Обучает LGBMRegressor на признаках X и целевой переменной y."""
        self.model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Возвращает прогноз продаж для матрицы признаков X."""
        if not self._is_fitted:
            raise RuntimeError("Сначала обучите модель методом fit().")

        predictions = np.asarray(self.model.predict(X), dtype=float)
        return predictions

    def rmse(
        self,
        X: pd.DataFrame | np.ndarray,
        y_true: pd.Series | np.ndarray,
    ) -> float:
        """Считает RMSE прогнозов модели для выборки (X, y_true).

        RMSE = sqrt(mean((y_true - y_pred)^2)).
        Чем меньше значение, тем лучше модель.
        """
        actual = np.asarray(y_true, dtype=float)
        predictions = self.predict(X)

        if actual.shape != predictions.shape:
            raise ValueError(
                "Число истинных значений и прогнозов должно совпадать: "
                f"{actual.shape} != {predictions.shape}."
            )

        mse = mean_squared_error(actual, predictions)
        return float(np.sqrt(mse))