from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Problem:
    name: str
    kernel: Callable
    rhs_first: Callable
    rhs_second: Callable
    exact: Callable
    a: float = 0.0
    b: float = 1.0
    lam: float = 1.0
    # Априорные границы |d_s(Ku)| и |d_ss(Ku)| для класса решений.
    derivative_bounds: tuple | None = None

    def rhs(self, x, kind):
        if kind not in (1, 2):
            raise ValueError("Род уравнения должен быть 1 или 2")
        return np.asarray((self.rhs_first if kind == 1 else self.rhs_second)(x), dtype=float)


def exponential_integral(x):
    """(exp(x)-1)/x с аналитическим продолжением F(0)=1."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-5
    t = x[small]
    out[small] = 1 + t / 2 + t**2 / 6 + t**3 / 24 + t**4 / 120
    np.divide(np.expm1(x), x, out=out, where=~small)
    return out


def stieltjes_integral(x):
    """integral_0^1 (1+s)/(1+x+s) ds."""
    x = np.asarray(x, dtype=float)
    return 1 - x * np.log1p(1 / (1 + x))


PROBLEMS = {
    'exponential': Problem(
        'K(x,s)=exp(xs); U(x)=1; λ=1/4',
        lambda x, s: np.exp(x * s), exponential_integral,
        lambda x: np.ones_like(x) - 0.25 * exponential_integral(x),
        lambda x: np.ones_like(x, dtype=float), lam=0.25,
        derivative_bounds=(float(np.e), float(np.e))),
    'stieltjes': Problem(
        'K(x,s)=1/(1+x+s); U(x)=1+x; λ=1',
        lambda x, s: 1 / (1 + x + s), stieltjes_integral,
        lambda x: 1 + x - stieltjes_integral(x),
        lambda x: 1 + x, derivative_bounds=(0.25, 0.3)),
}
