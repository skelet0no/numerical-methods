import numpy as np


DEFAULT_ALPHA = 1e-8
METHODS = {'rectangles': 'Правые прямоугольники', 'trapezoid': 'Трапеции'}


def make_grid(problem, n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Нужно целое N >= 2")
    if (not np.isfinite(problem.a) or not np.isfinite(problem.b)
            or problem.b <= problem.a or not np.isfinite(problem.lam)):
        raise ValueError("Нужны конечные a < b и lambda")
    return np.linspace(problem.a, problem.b, n + 1)


def quadrature(problem, n, method):
    full = make_grid(problem, n)
    h = (problem.b - problem.a) / n
    if method == 'rectangles':
        return full[1:], np.full(n, h)
    if method == 'trapezoid':
        weights = np.full(n + 1, h)
        weights[[0, -1]] = h / 2
        return full, weights
    raise ValueError("Неизвестный квадратурный метод")


def kernel_row(problem, x, nodes):
    values = np.broadcast_to(np.asarray(problem.kernel(x, nodes), dtype=float), nodes.shape)
    if not np.all(np.isfinite(values)):
        raise ValueError("Ядро содержит неконечные значения")
    return values


def integral_matrix(problem, n, method):
    x, weights = quadrature(problem, n, method)
    matrix = np.empty((len(x), len(x)))
    for i, xi in enumerate(x):
        matrix[i] = weights * kernel_row(problem, xi, x)
    return x, matrix


def sample_rhs(problem, x, kind, rhs_values=None):
    if kind not in (1, 2):
        raise ValueError("Род уравнения должен быть 1 или 2")
    f = problem.rhs(x, kind) if rhs_values is None else np.asarray(rhs_values, dtype=float)
    if f.shape != x.shape or not np.all(np.isfinite(f)):
        raise ValueError("Правая часть должна содержать конечное значение для каждого узла метода")
    return f


def quadrature_error_bound(problem, n, method):
    """Равномерная априорная граница |integral(Ku)-Q(Ku)|; None без данных."""
    make_grid(problem, n)
    if method not in METHODS:
        raise ValueError("Неизвестный квадратурный метод")
    if problem.derivative_bounds is None:
        return None
    bounds = np.asarray(problem.derivative_bounds, dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or np.any(bounds < 0):
        raise ValueError("Нужны две конечные неотрицательные границы производных")
    length = problem.b - problem.a
    h = length / n
    return length * h * bounds[0] / 2 if method == 'rectangles' else length * h**2 * bounds[1] / 12


class SingularSystemError(ValueError):
    """Вырожденная или численно неразрешимая без стабилизации система."""


def gaussian_elimination(matrix, rhs):
    """Метод Гаусса с частичным выбором главного элемента, без изменения входа."""
    a = np.array(matrix, dtype=float, copy=True)
    b = np.array(rhs, dtype=float, copy=True)
    if (a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0
            or b.shape != (a.shape[0],) or not np.all(np.isfinite(a))
            or not np.all(np.isfinite(b))):
        raise ValueError("Нужны конечные квадратная A и согласованный вектор b")
    n = len(b)
    tolerance = 32 * np.finfo(float).eps * n * float(np.max(np.abs(a)))
    for j in range(n):
        pivot = j + int(np.argmax(np.abs(a[j:, j])))
        if abs(a[pivot, j]) <= tolerance:
            raise SingularSystemError("Система вырождена или численно плохо обусловлена")
        if pivot != j:
            a[[j, pivot]] = a[[pivot, j]]
            b[[j, pivot]] = b[[pivot, j]]
        for i in range(j + 1, n):
            factor = a[i, j] / a[j, j]
            a[i, j:] -= factor * a[j, j:]
            a[i, j] = 0
            b[i] -= factor * b[j]
    result = np.zeros(n)
    for i in range(n - 1, -1, -1):
        result[i] = (b[i] - np.sum(a[i, i + 1:] * result[i + 1:])) / a[i, i]
    if not np.all(np.isfinite(result)):
        raise SingularSystemError("Получено неконечное решение системы")
    return result


def householder_least_squares(matrix, rhs):
    """min ||Ax-b||_2, m >= n: отражения Хаусхолдера и обратная подстановка. QR

    Не формируем A.T A, чтобы не возводить число обусловленности в квадрат.
    NumPy используется только для хранения и арифметики массивов.
    """
    a = np.array(matrix, dtype=float, copy=True)
    b = np.array(rhs, dtype=float, copy=True)
    if (a.ndim != 2 or a.shape[0] < a.shape[1] or a.shape[1] == 0
            or b.shape != (a.shape[0],)
            or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b))):
        raise ValueError("Нужны конечные A размера m×n, m>=n>0 и b размера m")
    n = a.shape[1]
    scale = float(np.max(np.abs(a)))
    tolerance = 32 * np.finfo(float).eps * max(a.shape) * scale
    for j in range(n):
        v = a[j:, j].copy()
        norm = float(np.sqrt(np.sum(v * v)))
        if norm <= tolerance:
            raise ValueError("Матрица не имеет полного столбцового ранга")
        v[0] += norm if v[0] >= 0 else -norm
        v /= np.sqrt(np.sum(v * v))
        projection = np.sum(v[:, None] * a[j:, j:], axis=0)
        a[j:, j:] -= 2 * v[:, None] * projection[None, :]
        b[j:] -= 2 * v * np.sum(v * b[j:])
    result = np.zeros(n)
    for i in range(n - 1, -1, -1):
        result[i] = (b[i] - np.sum(a[i, i + 1:] * result[i + 1:])) / a[i, i]
    return result


def difference_penalty(n, h):
    if (not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))
            or n < 2 or not np.isfinite(h) or h <= 0):
        raise ValueError("Нужны целое n >= 2 и конечное h > 0")
    penalty = np.zeros((n - 1, n))
    for i in range(n - 1):
        penalty[i, i], penalty[i, i + 1] = -1 / h, 1 / h
    return penalty


def tikhonov(matrix, rhs, alpha, penalty=None):
    """min ||Au-b||² + alpha ||Lu||²; L=I, если штраф не передан."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Нужно конечное alpha > 0")
    a = np.asarray(matrix, dtype=float)
    b = np.asarray(rhs, dtype=float)
    if a.ndim != 2 or min(a.shape) < 1 or b.shape != (a.shape[0],):
        raise ValueError("Несогласованные размеры A и b")
    m, n = a.shape
    if penalty is None:
        penalty = np.zeros((n, n))
        for i in range(n):
            penalty[i, i] = 1
    penalty = np.asarray(penalty, dtype=float)
    if penalty.ndim != 2 or penalty.shape[1] != n or not np.all(np.isfinite(penalty)):
        raise ValueError("Матрица штрафа L должна иметь n столбцов и конечные элементы")
    rows = penalty.shape[0]
    augmented = np.zeros((m + rows, n))
    augmented[:m] = a
    augmented[m:] = np.sqrt(alpha) * penalty
    return householder_least_squares(augmented, np.concatenate((b, np.zeros(rows))))


def discrepancy_choice(records, target):
    """Наибольшее alpha с невязкой <= target; None при недостижимом пороге."""
    if not np.isfinite(target) or target < 0:
        raise ValueError("Порог невязки должен быть конечным и неотрицательным")
    feasible = [r for r in records if r['residual_l2'] <= target]
    return max(feasible, key=lambda r: r['alpha']) if feasible else None


def solve(problem, n, kind=2, method='trapezoid', rhs_values=None, alpha=DEFAULT_ALPHA):
    """II род: (I-lambda*A)u=f. I род: Тихонов со штрафом за первые разности.

    rhs_values согласованы с узлами метода: N для правых прямоугольников,
    N+1 для трапеций. Начальных условий и f(a)=0 у Фредгольма нет.
    """
    x, matrix = integral_matrix(problem, n, method)
    f = sample_rhs(problem, x, kind, rhs_values)
    if kind == 1:
        penalty = difference_penalty(len(x), (problem.b - problem.a) / n)
        return x, tikhonov(matrix, f, alpha, penalty)
    system = -problem.lam * matrix
    for i in range(len(x)):
        system[i, i] += 1
    return x, gaussian_elimination(system, f)
