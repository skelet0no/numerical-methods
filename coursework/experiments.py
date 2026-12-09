"""Эксперименты Фредгольма: точность, шум, невязка и регуляризация."""

from dataclasses import dataclass

import numpy as np

from methods import (METHODS, DEFAULT_ALPHA, quadrature, integral_matrix, sample_rhs, quadrature_error_bound,
                     difference_penalty, tikhonov, discrepancy_choice, solve)


def error_metrics(problem, x, u):
    difference = u - problem.exact(x)
    return dict(error_max=float(np.max(np.abs(difference))))


def convergence_study(problem, sizes, kinds, methods, alpha=DEFAULT_ALPHA):
    records = []
    for kind in kinds:
        for method in methods:
            previous_error = previous_h = None
            for n in sizes:
                x, u = solve(problem, n, kind, method, alpha=alpha)
                metrics = error_metrics(problem, x, u)
                h = (problem.b - problem.a) / n
                error = metrics['error_max']
                order = None
                if previous_error is not None and error > 1e-13 and previous_error > 1e-13:
                    order = float(np.log(previous_error / error) / np.log(previous_h / h))
                records.append(dict(kind=kind, method=method, n=n, h=h,
                                    alpha=alpha if kind == 1 else None,
                                    **metrics, order=order))
                previous_error, previous_h = error, h
    return records


def noisy_rhs(problem, n, kind, delta, seed, method='trapezoid'):
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("Уровень шума должен быть конечным и неотрицательным")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed должен быть неотрицательным целым числом")
    x, _ = quadrature(problem, n, method)
    perturbation = np.random.default_rng(seed).uniform(-delta, delta, n + 1)
    if method == 'rectangles':
        perturbation = perturbation[1:]
    return problem.rhs(x, kind) + perturbation


def noise_study(problem, sizes, kinds, methods, deltas, seed, alpha=DEFAULT_ALPHA):
    records = []
    for delta in deltas:
        for n in sizes:
            for kind in kinds:
                for method in methods:
                    rhs = noisy_rhs(problem, n, kind, delta, seed, method)
                    x, u = solve(problem, n, kind, method, rhs_values=rhs, alpha=alpha)
                    records.append(dict(kind=kind, method=method, n=n, delta=delta,
                                        seed=seed, alpha=alpha if kind == 1 else None,
                                        **error_metrics(problem, x, u)))
    return records


@dataclass
class RegularizationStudy:
    x: np.ndarray
    records: list
    selected: dict | None
    chosen: np.ndarray | None
    target: float
    operator_bound: float | None


def regularization_study(problem, n, delta, seed, alphas,
                         method='trapezoid'):
    x, matrix = integral_matrix(problem, n, method)
    data = sample_rhs(problem, x, 1, noisy_rhs(problem, n, 1, delta, seed, method))
    penalty = difference_penalty(len(x), (problem.b - problem.a) / n)
    operator_bound = quadrature_error_bound(problem, n, method)
    target = 1.05 * np.sqrt(len(x)) * (delta + (operator_bound or 0))
    records, solutions = [], []
    for alpha in alphas:
        u = tikhonov(matrix, data, alpha, penalty)
        residual = np.sum(matrix * u[None, :], axis=1) - data
        records.append(dict(method=method, alpha=float(alpha), n=n, delta=delta, seed=seed,
                            **error_metrics(problem, x, u),
                            residual_l2=float(np.sqrt(np.sum(residual**2))),
                            target_l2=float(target), operator_bound=operator_bound))
        solutions.append(u)
    if not records:
        raise ValueError("Нужен непустой набор параметров alpha")
    selected = discrepancy_choice(records, target)
    chosen = next((u for r, u in zip(records, solutions) if r is selected), None)
    for record in records:
        record['selected_alpha'] = None if selected is None else selected['alpha']
    return RegularizationStudy(x, records, selected, chosen, float(target), operator_bound)


# Построение графиков по результатам экспериментов.

def solution_plot(problem, records, kinds, methods):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(kinds), 2, figsize=(12, 4 * len(kinds)), squeeze=False)
    for row, kind in enumerate(kinds):
        for method in methods:
            subset = [r for r in records if r['kind'] == kind and r['method'] == method]
            x = [r['x'] for r in subset]
            line, = axes[row, 0].plot(x, [r['numerical'] for r in subset], label=METHODS[method])
            axes[row, 0].plot(x, [r['exact'] for r in subset], '--', color=line.get_color())
            axes[row, 1].plot(x, [r['absolute_error'] for r in subset], label=METHODS[method])
        for col in range(2):
            axes[row, col].set(xlabel='x', ylabel='u(x)' if col == 0 else '|u − U|',
                               title=f'Фредгольм, {kind}-й род' + (' (Тихонов)' if kind == 1 else ''))
            axes[row, col].grid(True)
            axes[row, col].legend(fontsize=8)
    fig.suptitle(problem.name + '\nПунктир — точное решение')
    fig.tight_layout()
    return fig


def convergence_plot(problem, records, kinds, methods):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(kinds), figsize=(7 * len(kinds), 5), squeeze=False)
    for col, kind in enumerate(kinds):
        ax = axes[0, col]
        for method in methods:
            subset = [r for r in records if r['kind'] == kind and r['method'] == method]
            ax.loglog([r['h'] for r in subset], [r['error_max'] for r in subset], 'o-', label=METHODS[method])
        title = 'I род: ошибка при фиксированном α' if kind == 1 else 'II род: сходимость квадратур'
        ax.set(xlabel='h', ylabel='max |u − U|', title=title)
        ax.grid(True, which='both')
        ax.legend(fontsize=8)
    fig.suptitle(problem.name)
    fig.tight_layout()
    return fig


def noise_plot(problem, records, kinds, methods):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(kinds), figsize=(7 * len(kinds), 5), squeeze=False)
    deltas = sorted({r['delta'] for r in records})
    for col, kind in enumerate(kinds):
        for method in methods:
            for delta in deltas:
                subset = [r for r in records if r['kind'] == kind
                          and r['method'] == method and r['delta'] == delta]
                axes[0, col].loglog([r['n'] for r in subset], [r['error_max'] for r in subset],
                                    'o-', label=f'{METHODS[method]}, δ={delta:g}')
        axes[0, col].set(xlabel='N', ylabel='max |u − U|',
                         title=f'{kind}-й род: влияние шума' + ('; фиксированное α' if kind == 1 else ''))
        axes[0, col].grid(True, which='both')
        axes[0, col].legend(fontsize=8)
    fig.suptitle(problem.name)
    fig.tight_layout()
    return fig


def regularization_plot(problem, studies):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(studies), 3, figsize=(16, 5 * len(studies)), squeeze=False)
    for row, (method, study) in enumerate(studies.items()):
        axes[row, 0].plot(study.x, problem.exact(study.x), 'k--', label='Точное')
        if study.chosen is not None:
            axes[row, 0].plot(study.x, study.chosen, label=f"Тихонов, α={study.selected['alpha']:.2g}")
        axes[row, 0].set(xlabel='x', ylabel='u(x)', title=METHODS[method])
        records = study.records
        alphas = [r['alpha'] for r in records]
        axes[row, 1].loglog(alphas, [r['error_max'] for r in records], 'o-')
        axes[row, 1].set(xlabel='α', ylabel='max |u − U|', title='Ошибка (U известно только для оценки)')
        axes[row, 2].loglog(alphas, [r['residual_l2'] for r in records], 'o-', label='Невязка')
        if study.target > 0:
            axes[row, 2].axhline(study.target, color='k', linestyle='--', label='Шум + априорная ошибка квадратуры')
        axes[row, 2].set(xlabel='α', ylabel='||Au − fδ||₂', title='Выбор параметра')
        if study.selected is not None:
            for ax in axes[row, 1:]:
                ax.axvline(study.selected['alpha'], color='gray', linestyle=':')
        axes[row, 0].legend(fontsize=8)
        axes[row, 2].legend(fontsize=8)
        for ax in axes[row]:
            ax.grid(True, which='both')
    fig.suptitle(problem.name + '\nФредгольм I рода')
    fig.tight_layout()
    return fig
