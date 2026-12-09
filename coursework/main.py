"""Запуск: python -m coursework.main --problem stieltjes --n 80."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments import convergence_study, error_metrics, noise_study, regularization_study
from problems import PROBLEMS
from methods import METHODS, DEFAULT_ALPHA, solve


OUTPUT = Path(__file__).resolve().parent / 'results'
SEED = 123


def save_csv(path, records):
    if records:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def parser():
    result = argparse.ArgumentParser(description='Уравнения Фредгольма I и II рода: квадратуры и регуляризация')
    result.add_argument('--problem', choices=['all', *PROBLEMS], default='all')
    result.add_argument('--kind', choices=['both', '1', '2'], default='both', help='Род уравнения')
    result.add_argument('--method', choices=['both', *METHODS], default='both', help='Квадратурный метод')
    result.add_argument('--experiment', choices=['all', 'solution', 'convergence', 'noise', 'regularization'], default='all')
    result.add_argument('--n', type=int, default=80, help='Число интервалов для решения и регуляризации')
    result.add_argument('--noise', type=float, default=1e-3, help='Абсолютная граница шума δ')
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.n < 2:
        cli.error('Число интервалов должно быть >= 2')
    if not np.isfinite(args.noise) or args.noise < 0:
        cli.error('Нужно конечное noise >= 0')
    if args.experiment == 'regularization' and args.kind == '2':
        cli.error('Регуляризация реализована для первого рода')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .experiments import solution_plot, convergence_plot, noise_plot, regularization_plot

    kinds = [1, 2] if args.kind == 'both' else [int(args.kind)]
    methods = list(METHODS) if args.method == 'both' else [args.method]
    sizes = sorted({max(2, args.n // 4), max(2, args.n // 2), args.n, 2 * args.n, 4 * args.n})
    alpha = DEFAULT_ALPHA
    keys = list(PROBLEMS) if args.problem == 'all' else [args.problem]

    def enabled(name):
        return args.experiment in ('all', name)

    for key in keys:
        problem = PROBLEMS[key]
        folder = OUTPUT / key
        folder.mkdir(parents=True, exist_ok=True)
        print(f'\nФредгольм: {problem.name}', flush=True)
        if 1 in kinds:
            print(f'  Решение, сетки и шум I рода: Тихонов, фиксированное α={alpha:g}.', flush=True)

        def save_figure(fig, name):
            fig.savefig(folder / name, dpi=150)
            plt.close(fig)

        if enabled('solution'):
            records = []
            for kind in kinds:
                for method in methods:
                    x, u = solve(problem, args.n, kind, method, alpha=alpha)
                    metrics = error_metrics(problem, x, u)
                    print(f"  {kind}-й род, {METHODS[method]}: E∞={metrics['error_max']:.6e}")
                    records.extend(dict(kind=kind, method=method, n=args.n,
                                        alpha=alpha if kind == 1 else None,
                                        x=float(xi), numerical=float(ui), exact=float(problem.exact(xi)),
                                        absolute_error=float(abs(ui - problem.exact(xi))))
                                   for xi, ui in zip(x, u))
            save_csv(folder / 'solutions.csv', records)
            save_figure(solution_plot(problem, records, kinds, methods), 'solutions.png')
        if enabled('convergence'):
            records = convergence_study(problem, sizes, kinds, methods, alpha)
            for row in records:
                order = '—' if row['order'] is None else f"{row['order']:.3f}"
                print(f"  род={row['kind']}, {row['method']:10}, N={row['n']:4}: E∞={row['error_max']:.3e}, p={order}")
            if 1 in kinds:
                print('  I род: p описывает полную ошибку при фиксированном α; порядок квадратуры из него не следует.')
            save_csv(folder / 'convergence.csv', records)
            save_figure(convergence_plot(problem, records, kinds, methods), 'convergence.png')
        if enabled('noise'):
            deltas = sorted(set([0.0, args.noise / 10, args.noise]))
            records = noise_study(problem, sizes, kinds, methods, deltas, SEED, alpha)
            save_csv(folder / 'noise.csv', records)
            save_figure(noise_plot(problem, records, kinds, methods), 'noise.png')
            print(f'  Шум: δ={deltas}, seed={SEED}; возмущаются все узлы.')
        if enabled('regularization') and 1 in kinds:
            studies = {}
            for method in methods:
                alphas = np.logspace(-12, -1, 16)
                study = regularization_study(problem, args.n, args.noise, SEED, alphas,
                                             method=method)
                studies[method] = study
                print(f'  {METHODS[method]}: порог={study.target:.3e}.')
                if study.operator_bound is None:
                    print('  Нет априорной границы квадратуры: порог учитывает только шум дискретной задачи.')
                if study.selected is None:
                    print('  Порог недостижим на заданной сетке α; параметр не выбран.')
                else:
                    print(f"  Выбрано α={study.selected['alpha']:.3e}, E∞={study.selected['error_max']:.3e}.")
            save_csv(folder / 'regularization.csv', [r for s in studies.values() for r in s.records])
            solution_records = []
            for method, study in studies.items():
                for i, xi in enumerate(study.x):
                    solution_records.append(dict(method=method, x=float(xi), exact=float(problem.exact(xi)),
                                                 numerical=None if study.chosen is None else float(study.chosen[i]),
                                                 selected_alpha=None if study.selected is None else study.selected['alpha']))
            save_csv(folder / 'regularized_solution.csv', solution_records)
            save_figure(regularization_plot(problem, studies), 'regularization.png')
        print(f'  Результаты: {folder.resolve()}', flush=True)


if __name__ == '__main__':
    main()
