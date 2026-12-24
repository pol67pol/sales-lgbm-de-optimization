"""CLI-приложение для оптимизации гиперпараметров LightGBM.

Примеры запуска из корня проекта:
    python cli.py --config configs/de_lgbm.yaml --method all
    python cli.py --config configs/de_lgbm.yaml --method de
    python cli.py --config configs/de_lgbm.yaml --method grid
    python cli.py --config configs/de_lgbm.yaml --method random
    python cli.py --help
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from collections.abc import Sequence
from math import prod
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from src.plotting import plot_optimization_results
from src.utils import (
    load_config,
    resolve_project_path,
    run_de,
    run_grid,
    run_random,
)

LOGGER_NAME = "sales_lgbm_cli"

# Соответствие ключа метода, названия для вывода и функции запуска.
METHOD_RUNNERS: dict[str, tuple[str, Any]] = {
    "de": ("DE (rand/1/bin)", run_de),
    "grid": ("GridSearchCV", run_grid),
    "random": ("RandomizedSearchCV", run_random),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description=(
            "Оптимизация гиперпараметров LightGBM методами дифференциальной "
            "эволюции, GridSearchCV и RandomizedSearchCV."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/de_lgbm.yaml",
        help="Путь к YAML-файлу конфигурации",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["de", "grid", "random", "all"],
        default="all",
        help="Какой метод оптимизации запустить",
    )
    return parser.parse_args(argv)


def setup_logging(log_path: str | Path) -> logging.Logger:
    """Настраивает вывод логов одновременно в консоль и в файл."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Удаляем старые обработчики, если main() вызвали повторно в одном процессе.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    file_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_formatter = logging.Formatter(fmt="%(levelname)s | %(message)s")

    # Файл лога перезаписывается при каждом новом запуске CLI.
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def _expected_model_work(
    method_key: str,
    config: dict[str, Any],
) -> tuple[int, int]:
    """Возвращает (ожидаемое число кандидатов, ожидаемое число обучений).

    Число обучений включает все модели на фолдах CV плюс один финальный refit.
    """
    cv_splits = int(config.get("evaluation", {}).get("cv_splits", 3))

    if method_key == "de":
        de_config = config["de"]
        candidates = int(de_config["pop_size"]) * (int(de_config["max_iter"]) + 1)
        return candidates, candidates * cv_splits + 1

    if method_key == "grid":
        param_grid = config["grid"]["param_grid"]
        candidates = int(prod(len(values) for values in param_grid.values()))
        return candidates, candidates * cv_splits + 1

    if method_key == "random":
        candidates = int(config["random"]["n_iter"])
        return candidates, candidates * cv_splits + 1

    raise ValueError(f"Неизвестный метод: {method_key}")


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """Точка входа CLI: загружает конфиг, запускает методы, строит график."""
    args = parse_args(argv)
    config_path = resolve_project_path(args.config)
    config = load_config(config_path)

    paths_config = config["paths"]
    log_path = resolve_project_path(paths_config.get("log_path", "artifacts/run.log"))
    plot_path = resolve_project_path(
        paths_config.get("plot_path", "artifacts/convergence.png")
    )

    logger = setup_logging(log_path)

    if args.method == "all":
        method_keys = ["de", "grid", "random"]
    else:
        method_keys = [args.method]

    logger.info("Лабораторная работа: оптимизация гиперпараметров LightGBM")
    logger.info("Файл конфигурации: %s", config_path)
    logger.info(
        "Версии: Python %s | numpy %s | pandas %s | scikit-learn %s | LightGBM %s",
        platform.python_version(),
        np.__version__,
        pd.__version__,
        sklearn.__version__,
        lightgbm.__version__,
    )
    logger.info("Выбранный режим --method: %s", args.method)

    results: dict[str, dict[str, Any]] = {}
    total_start = time.perf_counter()

    for method_key in method_keys:
        display_name, runner = METHOD_RUNNERS[method_key]
        expected_candidates, expected_models = _expected_model_work(method_key, config)

        logger.info("-" * 72)
        logger.info("Запуск метода: %s", display_name)
        logger.info(
            "Ожидается кандидатов: %d; обучений LightGBM: %d "
            "(включая фолды CV и финальный refit)",
            expected_candidates,
            expected_models,
        )
        logger.info(
            "Метод может работать несколько минут. Пожалуйста, не закрывайте терминал."
        )

        result = runner(config)
        results[method_key] = result

        logger.info(
            "Метод %s завершён за %.2f с",
            result["display_name"],
            result["elapsed_sec"],
        )
        logger.info("  Лучшие гиперпараметры: %s", result["best_params"])
        logger.info(
            "  CV RMSE: %.6f | Train RMSE: %.6f | Test RMSE: %.6f | "
            "обучено моделей: %d",
            result["cv_rmse"],
            result["train_rmse"],
            result["test_rmse"],
            result["n_models"],
        )

    total_elapsed = time.perf_counter() - total_start

    # Итоговая сводка в консоль и в файл лога.
    logger.info("=" * 72)
    logger.info("ИТОГОВОЕ СРАВНЕНИЕ МЕТОДОВ (общее время: %.2f с)", total_elapsed)
    logger.info("=" * 72)

    sorted_results = sorted(results.values(), key=lambda item: item["cv_rmse"])
    for place, result in enumerate(sorted_results, start=1):
        logger.info(
            "%d. %-20s | CV RMSE = %.6f | Train RMSE = %.6f | "
            "Test RMSE = %.6f | моделей = %d | время = %.1f с",
            place,
            result["display_name"],
            result["cv_rmse"],
            result["train_rmse"],
            result["test_rmse"],
            result["n_models"],
            result["elapsed_sec"],
        )
        logger.info("   параметры: %s", result["best_params"])

    best_result = sorted_results[0]
    logger.info(
        "Лучший результат по CV RMSE: %s (CV RMSE = %.6f, Test RMSE = %.6f)",
        best_result["display_name"],
        best_result["cv_rmse"],
        best_result["test_rmse"],
    )

    # Строим и сохраняем общий график.
    saved_plot_path = plot_optimization_results(results, plot_path)
    logger.info("График сохранён: %s", saved_plot_path)
    logger.info("Лог сохранён: %s", log_path)

    return results


if __name__ == "__main__":
    main()