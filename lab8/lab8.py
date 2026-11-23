from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


A = 1.0
LX = np.pi / 4
LY = np.log(2)
T = 1.0
NX = NY = 40
STEPS = 100
METHODS = {"Переменных направлений": "adi", "Дробных шагов": "fractional"}


def analytical_solution(x, y, t, a=A):
    return np.cos(2 * x) * np.sinh(y) * np.exp(-3 * a * t)


def sweep(a, b, c, d):
    n = len(d)
    p = np.zeros(n)
    q = np.zeros_like(d, dtype=float)
    p[0] = -c[0] / b[0]
    q[0] = d[0] / b[0]
    for i in range(1, n):
        denominator = b[i] + a[i] * p[i - 1]
        p[i] = -c[i] / denominator
        q[i] = (d[i] - a[i] * q[i - 1]) / denominator
    u = np.zeros_like(q)
    u[-1] = q[-1]
    for i in range(n - 2, -1, -1):
        u[i] = p[i] * u[i + 1] + q[i]
    return u


def direction_sweep(rhs, r, h, left, right, neumann_left=False):
    n = len(rhs) - 1
    a = np.full(n + 1, -r)
    b = np.full(n + 1, 1 + 2 * r)
    c = np.full(n + 1, -r)
    d = rhs.copy()
    a[0], c[n] = 0, 0
    if neumann_left:
        factor = -1 / c[1]
        b[0], c[0] = -3 - factor * a[1], 4 - factor * b[1]
        d[0] = 2 * h * left - factor * d[1]
        a[n], b[n], d[n] = 0, 1, right
    else:
        b[0], c[0], d[0] = 1, 0, left
        factor = 1 / a[n - 1]
        a[n], b[n] = -4 - factor * b[n - 1], 3 - factor * c[n - 1]
        d[n] = 2 * h * right - factor * d[n - 1]
    return sweep(a, b, c, d)


def set_boundaries(u, x, y, t, a):
    decay = np.exp(-3 * a * t)
    u[0, 1:-1] = (4 * u[1, 1:-1] - u[2, 1:-1]
                    - 2 * (y[1] - y[0]) * np.cos(2 * x[1:-1]) * decay) / 3
    u[1:-1, -1] = (4 * u[1:-1, -2] - u[1:-1, -3]
                     - 4 * (x[1] - x[0]) * np.sinh(y[1:-1]) * decay) / 3
    u[:, 0] = np.sinh(y) * decay
    u[-1, :] = 0.75 * np.cos(2 * x) * decay
    u[0, -1] = (4 * u[1, -1] - u[2, -1]
                  - 2 * (y[1] - y[0]) * np.cos(2 * x[-1]) * decay) / 3


def solve(nx, ny, steps, method, end_time=T, a=A):
    if (any(not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_))
            for v in (nx, ny, steps)) or nx < 2 or ny < 2 or steps < 1):
        raise ValueError("Нужны целые nx, ny >= 2 и steps >= 1")
    if not np.isfinite(end_time) or end_time <= 0 or not np.isfinite(a) or a <= 0:
        raise ValueError("Нужны конечные end_time > 0 и a > 0")
    x = np.linspace(0, LX, nx + 1)
    y = np.linspace(0, LY, ny + 1)
    t = np.linspace(0, end_time, steps + 1)
    hx, hy, tau = LX / nx, LY / ny, end_time / steps
    weight = 0.5 if method == "adi" else 1.0
    rx, ry = weight * a * tau / hx**2, weight * a * tau / hy**2
    u = np.zeros((steps + 1, ny + 1, nx + 1))
    u[0] = np.cos(2 * x[None, :]) * np.sinh(y[:, None])

    for k in range(steps):
        old = u[k]
        half_time = (t[k] + t[k + 1]) / 2
        half_decay = np.exp(-3 * a * half_time)
        rhs = old[1:-1, :].copy()
        if method == "adi":
            rhs += ry * (old[:-2, :] - 2 * old[1:-1, :] + old[2:, :])
        half = np.zeros_like(old)
        half[1:-1, :] = direction_sweep(
            rhs.T, rx, hx, np.sinh(y[1:-1]) * half_decay,
            -2 * np.sinh(y[1:-1]) * half_decay).T
        set_boundaries(half, x, y, half_time, a)

        rhs = half[:, 1:-1].copy()
        if method == "adi":
            rhs += rx * (half[:, :-2] - 2 * half[:, 1:-1] + half[:, 2:])
        decay = np.exp(-3 * a * t[k + 1])
        u[k + 1, :, 1:-1] = direction_sweep(
            rhs, ry, hy, np.cos(2 * x[1:-1]) * decay,
            0.75 * np.cos(2 * x[1:-1]) * decay, neumann_left=True)
        set_boundaries(u[k + 1], x, y, t[k + 1], a)
    return x, y, t, u


def errors(x, y, t, u, a=A):
    exact = analytical_solution(x[None, None, :], y[None, :, None],
                                t[:, None, None], a)
    return np.max(np.abs(u - exact), axis=(1, 2))


def grid_study():
    ns = np.array([10, 20, 40, 80])
    time_steps = np.array([10, 20, 40, 80])
    fixed_n, fixed_steps = 80, 400
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, (name, method) in enumerate(METHODS.items()):
        for col in range(3):
            values = []
            for size in (time_steps if col == 2 else ns):
                nx = size if col == 0 else fixed_n
                ny = size if col == 1 else fixed_n
                steps = size if col == 2 else fixed_steps
                x, y, t, u = solve(nx, ny, steps, method)
                error = errors(x, y, t, u)[-1]
                values.append(error)
                print(f"{name}: hx={LX/nx:.6f}, hy={LY/ny:.6f}, "
                      f"τ={T/steps:.6f}, ошибка(T)={error:.6e}")
            mesh_steps = [LX / ns, LY / ns, T / time_steps][col]
            axes[row, col].loglog(mesh_steps, values, 'o-')
            axes[row, col].set(title=name, xlabel=[
                "hx (при постоянных hy, τ)", "hy (при постоянных hx, τ)",
                "τ (при постоянных hx, hy)"][col], ylabel="max |u(x,y,T) − U(x,y,T)|")
            axes[row, col].grid(True, which="both")
    fig.suptitle(f"Зависимость погрешности от шагов сетки, T = {T:g}")
    fig.tight_layout()
    return fig


def main():
    print(f"ЛР 8, вариант 6: a={A:g}, Nx={NX}, Ny={NY}, K={STEPS}")
    print(f"hx={LX/NX:.6f}, hy={LY/NY:.6f}, τ={T/STEPS:.6f}")
    print("Производные на границах: 3 точки, O(h^2)")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig_err, err_axes = plt.subplots(1, 2, figsize=(12, 4))
    fig_time, time_ax = plt.subplots(figsize=(8, 5))
    for row, (name, method) in enumerate(METHODS.items()):
        x, y, t, u = solve(NX, NY, STEPS, method)
        error = errors(x, y, t, u)
        print(f"\n{name}")
        for moment in [0.25 * T, 0.5 * T, T]:
            k = round(moment / T * STEPS)
            j, i = NY // 2, NX // 2
            line, = axes[row, 0].plot(x, u[k, j], label=f"t={t[k]:.3f}")
            axes[row, 0].plot(x, analytical_solution(x, y[j], t[k]),
                              '--', color=line.get_color())
            line, = axes[row, 1].plot(y, u[k, :, i], label=f"t={t[k]:.3f}")
            axes[row, 1].plot(y, analytical_solution(x[i], y, t[k]),
                              '--', color=line.get_color())
            print(f"t={t[k]:.6f}: max |u−U| = {error[k]:.6e}")
        for col, xlabel in enumerate(["x", "y"]):
            axes[row, col].set(title=f"{name}, " + (
                f"y={y[NY//2]:.3f}" if col == 0 else f"x={x[NX//2]:.3f}"),
                xlabel=xlabel, ylabel="u(x,y,t)")
            axes[row, col].grid()
            axes[row, col].legend(fontsize=8)
        final_error = np.abs(u[-1] - analytical_solution(x[None, :], y[:, None], T))
        mesh = err_axes[row].pcolormesh(x, y, final_error, shading="auto")
        err_axes[row].set(title=f"{name}, t={T:g}", xlabel="x", ylabel="y")
        fig_err.colorbar(mesh, ax=err_axes[row], label="|u − U|")
        time_ax.plot(t, error, label=name)
    fig.suptitle("Сплошные линии — численно, пунктир — точное решение")
    fig.tight_layout()
    fig_err.tight_layout()
    time_ax.set(xlabel="t", ylabel="max |u − U|", title="Погрешность по времени")
    time_ax.grid()
    time_ax.legend()
    fig_time.tight_layout()
    print("\nИсследование сетки:\n")
    fig_grid = grid_study()
    folder = Path(__file__).resolve().parent / "plots"
    folder.mkdir(exist_ok=True)
    for figure, filename in [(fig, "solutions.png"), (fig_err, "errors.png"),
                             (fig_time, "time_errors.png"), (fig_grid, "grid_study.png")]:
        figure.savefig(folder / filename, dpi=150)
    print(f"\nГрафики сохранены в {folder}")
    plt.show()


if __name__ == "__main__":
    main()
