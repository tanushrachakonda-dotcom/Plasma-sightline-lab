"""AI-assisted educational reference for fictional line-sum tomography.

Run: python sightline_reference.py
Requires: scipy, numpy. No real fusion or propulsion measurements are used.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import inf, isclose
import numpy as np
from scipy.optimize import linprog


@dataclass
class Bounds:
    status: str
    q_min: float | None
    q_max: float | None
    width: float | None


def masks(n: int) -> tuple[np.ndarray, list[str]]:
    """One row of A per horizontal or vertical idealized line."""
    rows, cols = np.indices((n, n))
    views = [rows == i for i in range(n)] + [cols == i for i in range(n)]
    labels = [f"row {i+1}" for i in range(n)] + [f"column {i+1}" for i in range(n)]
    return np.array(views, dtype=float).reshape(2*n, n*n), labels


def diagonal(n: int, kind: str = 'main') -> np.ndarray:
    r, c = np.indices((n, n))
    line = {'main': r == c, 'opposite': r+c == n-1,
            'right': c == r+1, 'left': r+c == n-2}[kind]
    return line.astype(float).ravel()


def region(n: int) -> np.ndarray:
    """Top-left cell in the lesson, bottom-right 3x3 in the 8x8 lab."""
    c = np.zeros((n, n))
    c[0, 0] = 1 if n == 2 else 0
    if n == 8:
        c[5:, 5:] = 1
    return c.ravel()


def bounds(A: np.ndarray, y: np.ndarray, c: np.ndarray, eps: float = 0) -> Bounds:
    """Min/max c.T @ x subject to x>=0 and |A@x-y|<=eps.

    Failed sensors are removed from A and y. A missing reading is never zero.
    """
    A, y, c = np.asarray(A, float), np.asarray(y, float), np.asarray(c, float)
    if eps < 0 or A.ndim != 2 or A.shape[1] != c.size or A.shape[0] != y.size:
        raise ValueError('invalid dimensions or tolerance')
    ub = np.vstack((A, -A))
    rhs = np.r_[y+eps, -y+eps]
    opts = dict(A_ub=ub, b_ub=rhs, bounds=(0, None), method='highs')
    lo = linprog(c, **opts)
    hi = linprog(-c, **opts)
    if lo.status == 2 or hi.status == 2:
        return Bounds('infeasible', None, None, None)
    if lo.status not in (0, 3) or hi.status not in (0, 3):
        return Bounds('solver_error', None, None, None)
    q_min = -inf if lo.status == 3 else float(lo.fun)
    q_max = inf if hi.status == 3 else float(-hi.fun)
    return Bounds('unbounded' if inf in (q_max, -q_min) else 'finite',
                  q_min, q_max, q_max-q_min)



def minimum_energy_point(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Model 1 teaching example: select the minimum squared-cell exact fit.

    The pseudoinverse gives the minimum-norm exact fit. For other readings it
    can have negative cells, so reject those cases rather than silently call
    this a valid nonnegative reconstruction. This is used only for the 2x2
    illustration; it is not the proposed experiment's reconstruction method.
    """
    A, y = np.asarray(A, float), np.asarray(y, float)
    if A.ndim != 2 or y.size != A.shape[0]:
        raise ValueError('invalid dimensions')
    point, *_ = np.linalg.lstsq(A, y, rcond=None)
    if np.max(np.abs(A@point-y)) > 1e-7 or np.min(point) < -1e-7:
        raise ValueError('minimum-norm exact fit is infeasible here')
    return np.maximum(point, 0)


def reduction(before: Bounds, after: Bounds) -> float | None:
    """Return percentage only when the finite baseline width is positive."""
    if before.width is None or after.width is None or not np.isfinite(before.width) or before.width <= 0:
        return None
    return 100*(before.width-after.width)/before.width


def demo() -> None:
    x = np.array([[6., 0.], [0., 6.]]).ravel()
    A, _ = masks(2)
    y, c = A@x, region(2)
    before = bounds(A, y, c)
    after = bounds(np.vstack((A, diagonal(2))), np.r_[y, diagonal(2)@x], c)
    assert isclose(before.width, 6) and isclose(after.q_min, 6)
    point = minimum_energy_point(A, y)
    assert isclose(c @ point, 3) and isclose(c @ x, 6)
    print('2x2 point estimate', float(c @ point), 'painted truth', float(c @ x))
    print('2x2 bounds', before, after, 'reduction %', reduction(before, after))

    bad_y = y.copy(); bad_y[0] += 1
    assert bounds(A, bad_y, c).status == 'infeasible'
    assert bounds(np.zeros((0, 4)), np.zeros(0), c).status == 'unbounded'
    assert bounds(np.eye(4), x, c).width == 0
    assert reduction(bounds(np.eye(4), x, c), after) is None

    x8 = np.array([round(9*np.exp(-((i%8-3.5)**2+((i//8)-3.5)**2)/2)) for i in range(64)])
    A8, labels = masks(8)
    keep = [i for i in range(16) if i not in (2, 5)]
    A8, c8 = A8[keep], region(8)
    b = bounds(A8, A8@x8, c8)
    d = diagonal(8)
    a = bounds(np.vstack((A8, d)), np.r_[A8@x8, d@x8], c8)
    print('8x8 illustrative', b, a, 'reduction %', reduction(b, a))
    print('failed sensors:', labels[2], labels[5])


if __name__ == '__main__':
    demo()
