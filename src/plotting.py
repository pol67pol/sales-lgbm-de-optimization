"""Построение графика сходимости и сравнения методов оптимизации."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Используем неинтерактивный backend, чтобы график просто сохранялся в файл
# и не пытался открыть отдельное окно.
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# Цвета для методов оптимизации.
METHOD_COLORS: dict[str, str] = {
    "de": "#1f77b4",      # синий
    "grid": "#d62728",    # красный
    "random": "#2ca02c",  # зелёный
}

FALLBACK_COLORS: list[str] = ["#9467bd", "#ff7f0e", "#17becf", "#8c564b"]


def _as_result_list(
    results: Mapping[str, dict[str, Any]] | Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Приводит результаты к списку словарей."""
    if isinstance(results, Mapping):
        result_list = list(results.values())
    else:
        result_list = list(results)

    if not result_list:
        raise ValueError("Нет результатов оптимизации для построения графика.")
    return result_list


def plot_optimization_results(
    results: Mapping[str, dict[str, Any]] | Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Строит график сходимости и сравнения методов и сохраняет его в PNG.

    Параметры
    ---------
    results:
        Словарь {method_key: result_dict} или список результатов, которые
        возвращают функции run_de, run_grid, run_random.
    output_path:
        Путь для сохранения изображения, например artifacts/convergence.png.

    Возвращает
    ----------
    Path
        Абсолютный путь к сохранённому файлу.
    """
    result_list = _as_result_list(results)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, (axis_convergence, axis_comparison) = plt.subplots(
        1,
        2,
        figsize=(16, 6.4),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
        constrained_layout=True,
    )

    figure.suptitle(
        "Оптимизация гиперпараметров LightGBM: сходимость и сравнение методов",
        fontsize=15,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Левая панель: кривые сходимости по числу обученных моделей.
    # ------------------------------------------------------------------
    all_history_values: list[float] = []

    for index, result in enumerate(result_list):
        method_key = str(result.get("method", ""))
        display_name = str(result.get("display_name", method_key))
        color = METHOD_COLORS.get(
            method_key,
            FALLBACK_COLORS[index % len(FALLBACK_COLORS)],
        )

        history = list(result.get("history", []))
        model_counts = list(result.get("history_model_counts", []))

        if not history or len(history) != len(model_counts):
            continue

        line_width = 2.5 if method_key == "de" else 1.9
        axis_convergence.plot(
            model_counts,
            history,
            color=color,
            linewidth=line_width,
            marker="o",
            markersize=3.8 if method_key != "de" else 4.8,
            label=str(display_name),
        )

        # Выделяем последнюю точку кривой.
        axis_convergence.scatter(
            [model_counts[-1]],
            [history[-1]],
            color=color,
            s=45,
            zorder=5,
        )

        # Подписываем итоговое лучшее значение около последней точки.
        axis_convergence.annotate(
            f"{history[-1]:.3f}",
            xy=(model_counts[-1], history[-1]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=color,
            fontweight="bold",
        )

        all_history_values.extend(float(value) for value in history)

    axis_convergence.set_title(
        "Сходимость по числу обученных моделей",
        fontsize=12,
        fontweight="bold",
    )
    axis_convergence.set_xlabel("Накопленное число обученных моделей LightGBM")
    axis_convergence.set_ylabel("Лучший средний CV RMSE (меньше — лучше)")
    axis_convergence.grid(True, linestyle="--", alpha=0.35)
    axis_convergence.set_axisbelow(True)
    axis_convergence.legend(loc="best", fontsize=9)

    if all_history_values:
        low = min(all_history_values)
        high = max(all_history_values)
        span = max(high - low, abs(high) * 0.02, 1e-6)
        axis_convergence.set_ylim(low - 0.08 * span, high + 0.20 * span)
        axis_convergence.set_xlim(left=0)

    # ------------------------------------------------------------------
    # Правая панель: итоговое сравнение CV RMSE и Test RMSE.
    # ------------------------------------------------------------------
    methods_count = len(result_list)
    positions = np.arange(methods_count)
    bar_width = 0.36

    cv_values = [float(result["cv_rmse"]) for result in result_list]
    test_values = [float(result["test_rmse"]) for result in result_list]

    bars_cv = axis_comparison.bar(
        positions - bar_width / 2,
        cv_values,
        width=bar_width,
        color="#1f77b4",
        label="CV RMSE (цель оптимизации)",
    )
    bars_test = axis_comparison.bar(
        positions + bar_width / 2,
        test_values,
        width=bar_width,
        color="#ff7f0e",
        label="Test RMSE (отложенная выборка)",
    )

    # Подписываем высоту каждого столбца.
    for bar_group in (bars_cv, bars_test):
        for bar in bar_group:
            height = float(bar.get_height())
            axis_comparison.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    tick_labels = [
        f"{result['display_name']}\nмоделей: {int(result['n_models'])}"
        for result in result_list
    ]
    axis_comparison.set_xticks(positions)
    axis_comparison.set_xticklabels(tick_labels, fontsize=9)

    axis_comparison.set_title(
        "Итоговое сравнение методов",
        fontsize=12,
        fontweight="bold",
    )
    axis_comparison.set_ylabel("RMSE (меньше — лучше)")
    axis_comparison.grid(True, axis="y", linestyle="--", alpha=0.35)
    axis_comparison.set_axisbelow(True)

    max_bar_value = max(cv_values + test_values)
    axis_comparison.set_ylim(0.0, max_bar_value * 1.18 if max_bar_value > 0 else 1.0)
    axis_comparison.legend(loc="upper left", fontsize=8)

    figure.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    return output_path.resolve()