"""Ядро дифференциальной эволюции: классический алгоритм DE/rand/1/bin.

Класс DifferentialEvolution реализован с нуля на numpy и не использует
готовые библиотеки эволюционной оптимизации.

Обозначения:
    NP  - размер популяции (pop_size);
    D   - размерность задачи (число оптимизируемых параметров);
    F   - коэффициент масштабирования мутации;
    CR  - вероятность биномиального скрещивания;
    L   - нижние границы параметров;
    U   - верхние границы параметров.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


class DifferentialEvolution:
    """Классическая дифференциальная эволюция DE/rand/1/bin.

    Алгоритм предназначен для минимизации целевой функции objective(x).
    Одна особь популяции - это вектор вещественных чисел длины D.

    Схема одного поколения:
        1. Для каждой особи x_i выбираются три различные случайные особи
           x_r1, x_r2, x_r3, отличные от x_i.
        2. Мутация DE/rand/1:
               v_i = clip(x_r1 + F * (x_r2 - x_r3), L, U).
        3. Биномиальное скрещивание с гарантированным переносом j_rand:
               u_i[j] = v_i[j], если j == j_rand или random() < CR,
               u_i[j] = x_i[j] иначе.
        4. Жадная селекция:
               если objective(u_i) <= objective(x_i), заменить x_i на u_i.

    После каждого поколения сохраняется лучшее найденное значение целевой
    функции. История пригодна для построения графика сходимости.
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        bounds: Sequence[tuple[float, float]],
        pop_size: int = 10,
        F: float = 0.6,
        CR: float = 0.8,
        max_iter: int = 10,
        seed: int | None = 42,
    ) -> None:
        """Сохраняет настройки алгоритма и проверяет их корректность.

        Параметры
        ---------
        objective:
            Минимизируемая функция. Принимает одномерный numpy-массив длины D,
            возвращает одно число — значение функции (например, RMSE).
        bounds:
            Список пар (нижняя_граница, верхняя_граница) для каждой размерности.
            Например: [(15, 127), (0.01, 0.3), (5, 80), (3, 12)].
        pop_size:
            Количество особей в популяции. Для схемы rand/1 нужно не менее 4,
            чтобы для каждой особи нашлись три другие различные особи.
        F:
            Коэффициент масштабирования разности в мутации, обычно (0, 2].
        CR:
            Вероятность скрещивания по каждой координате, от 0 до 1.
        max_iter:
            Количество поколений эволюции.
        seed:
            Зерно генератора случайных чисел для воспроизводимости.
        """
        if not callable(objective):
            raise TypeError("objective должна быть вызываемой функцией.")

        bounds_array = np.asarray(bounds, dtype=float)
        if bounds_array.ndim != 2 or bounds_array.shape[1] != 2:
            raise ValueError(
                "bounds должен быть последовательностью пар (нижняя_граница, верхняя_граница)."
            )
        if bounds_array.shape[0] == 0:
            raise ValueError("bounds должен содержать хотя бы одну размерность.")

        lower = bounds_array[:, 0].copy()
        upper = bounds_array[:, 1].copy()

        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("Все границы должны быть конечными числами.")
        if np.any(lower > upper):
            raise ValueError("Нижняя граница не может быть больше верхней.")

        if not isinstance(pop_size, (int, np.integer)) or isinstance(pop_size, bool):
            raise TypeError("pop_size должен быть целым числом.")
        if int(pop_size) < 4:
            raise ValueError("Для DE/rand/1 размер популяции должен быть не меньше 4.")

        F = float(F)
        CR = float(CR)

        if not np.isfinite(F) or not (0.0 < F <= 2.0):
            raise ValueError("Коэффициент мутации F должен находиться в интервале (0, 2].")
        if not np.isfinite(CR) or not (0.0 <= CR <= 1.0):
            raise ValueError("Вероятность скрещивания CR должна находиться в интервале [0, 1].")

        if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, bool):
            raise TypeError("max_iter должен быть целым числом.")
        if int(max_iter) < 1:
            raise ValueError("max_iter должен быть не меньше 1.")

        # Сохраняем целевую функцию и параметры алгоритма.
        self.objective = objective
        self.bounds = bounds_array.copy()
        self.lower = lower
        self.upper = upper
        self.dimensions = int(lower.size)
        self.pop_size = int(pop_size)
        self.F = F
        self.CR = CR
        self.max_iter = int(max_iter)
        self.seed = seed

        # Генератор случайных чисел создаётся заново в начале run(),
        # чтобы повторный запуск с тем же seed давал тот же результат.
        self.rng = np.random.default_rng(seed)

        # Результаты и служебные поля заполняются в процессе run().
        self.population: np.ndarray | None = None
        self.fitness: np.ndarray | None = None
        self.best_vector: np.ndarray | None = None
        self.best_fitness: float = float("inf")
        self.history: list[float] = []
        self.n_evaluations: int = 0

    def _evaluate(self, vector: np.ndarray) -> float:
        """Вычисляет целевую функцию и считает число обращений к ней.

        В объективную функцию передаётся копия вектора, чтобы она случайно
        не изменила особь популяции. Нечисловые значения (NaN, inf)
        считаются неудачными и заменяются на +бесконечность.
        """
        self.n_evaluations += 1
        value = float(self.objective(vector.copy()))
        if not np.isfinite(value):
            return float("inf")
        return value

    def run(self) -> tuple[np.ndarray, float]:
        """Запускает эволюцию и возвращает (лучший_вектор, лучшее_значение)."""
        # Сбрасываем генератор и историю, чтобы метод можно было вызвать повторно.
        self.rng = np.random.default_rng(self.seed)
        self.history = []
        self.n_evaluations = 0
        self.best_fitness = float("inf")
        self.best_vector = None

        # 1. Инициализация популяции равномерно случайными векторами в [L, U].
        span = self.upper - self.lower
        self.population = self.lower + self.rng.random(
            (self.pop_size, self.dimensions)
        ) * span

        # Оцениваем все особи начальной популяции.
        self.fitness = np.empty(self.pop_size, dtype=float)
        for index in range(self.pop_size):
            self.fitness[index] = self._evaluate(self.population[index])

        # Запоминаем лучшую особь начальной популяции.
        best_index = int(np.argmin(self.fitness))
        self.best_vector = self.population[best_index].copy()
        self.best_fitness = float(self.fitness[best_index])

        all_indices = np.arange(self.pop_size)

        # 2. Основной цикл по поколениям.
        for _generation in range(1, self.max_iter + 1):
            # Проходим по всем особям текущего поколения.
            for target_index in range(self.pop_size):
                # Выбираем три различные особи, ни одна из которых не равна целевой.
                candidates = np.delete(all_indices, target_index)
                chosen = self.rng.choice(candidates, size=3, replace=False)
                r1, r2, r3 = (int(value) for value in chosen)

                # Мутация DE/rand/1 с обрезкой по границам [L, U].
                mutant = self.population[r1] + self.F * (
                    self.population[r2] - self.population[r3]
                )
                mutant = np.clip(mutant, self.lower, self.upper)

                # Биномиальное скрещивание.
                # Случайно выбираем индекс, который точно придёт от мутанта.
                j_rand = int(self.rng.integers(0, self.dimensions))

                # Для каждой координаты с вероятностью CR берём значение мутанта.
                crossover_mask = self.rng.random(self.dimensions) < self.CR
                crossover_mask[j_rand] = True

                trial = np.where(
                    crossover_mask,
                    mutant,
                    self.population[target_index],
                )

                # Оцениваем пробный вектор.
                trial_fitness = self._evaluate(trial)

                # Жадная селекция: заменяем родителя, только если пробный не хуже.
                if trial_fitness <= self.fitness[target_index]:
                    self.population[target_index] = trial
                    self.fitness[target_index] = trial_fitness

            # После завершения поколения находим лучшую особь всей популяции.
            generation_best_index = int(np.argmin(self.fitness))
            generation_best_fitness = float(self.fitness[generation_best_index])

            # Обновляем глобально лучшее решение, если стало строго лучше.
            if generation_best_fitness < self.best_fitness:
                self.best_fitness = generation_best_fitness
                self.best_vector = self.population[generation_best_index].copy()

            # Сохраняем лучшее значение целевой функции после этого поколения.
            self.history.append(float(self.best_fitness))

        # Возвращаем копию, чтобы внешний код не мог случайно изменить результат.
        assert self.best_vector is not None
        return self.best_vector.copy(), float(self.best_fitness)


def _demo_objective(vector: np.ndarray) -> float:
    """Тестовая функция для мини-проверки: сумма квадратов отклонений.

    Её единственный минимум равен 0 в точке [3, -2, 1.5].
    """
    target = np.array([3.0, -2.0, 1.5], dtype=float)
    difference = vector - target
    return float(np.dot(difference, difference))


def main() -> None:
    """Мини-проверка работы алгоритма на простой известной функции."""
    bounds = [(-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)]

    optimizer = DifferentialEvolution(
        objective=_demo_objective,
        bounds=bounds,
        pop_size=30,
        F=0.6,
        CR=0.8,
        max_iter=100,
        seed=42,
    )

    best_vector, best_fitness = optimizer.run()

    print("Мини-проверка DifferentialEvolution (DE/rand/1/bin)")
    print(f"Лучший найденный вектор: {np.round(best_vector, 6)}")
    print(f"Лучшее значение функции: {best_fitness:.10f}")
    print("Ожидаемый минимум: 0 в точке [3, -2, 1.5]")
    print(f"Поколений в истории: {len(optimizer.history)}")
    print(f"Обращений к целевой функции: {optimizer.n_evaluations}")

    history_is_monotone = all(
        optimizer.history[index + 1] <= optimizer.history[index] + 1e-12
        for index in range(len(optimizer.history) - 1)
    )
    print(f"История лучшего значения не ухудшается: {history_is_monotone}")

    if len(optimizer.history) != optimizer.max_iter:
        raise RuntimeError("История должна содержать по одному значению на поколение.")
    if optimizer.n_evaluations != optimizer.pop_size * (optimizer.max_iter + 1):
        raise RuntimeError("Неверное число обращений к целевой функции.")
    if not history_is_monotone:
        raise RuntimeError("Лучшее значение целевой функции ухудшилось!")
    if best_fitness > 1e-6:
        raise RuntimeError("Алгоритм не сошёлся к известному минимуму.")


if __name__ == "__main__":
    main()