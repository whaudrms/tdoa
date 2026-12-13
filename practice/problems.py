"""과제에서 사용하는 2변수 최소제곱 문제 모음.  (제공 코드: 수정하지 마세요)

모든 문제는 다음 형태입니다.

    minimize   f(x) = 0.5 * ||r(x)||^2          x ∈ R^2
    subject to h(x) = 0                         (constrained 문제만)

솔버에서 쓸 수 있는 메서드
--------------------------
residual(x)                 r(x)                         shape (m,)
jacobian(x)                 J(x) = ∂r/∂x                 shape (m, 2)
objective(x)                f(x) = 0.5 rᵀr               float
gradient(x)                 ∇f(x) = Jᵀr                  shape (2,)
gn_hessian(x)               JᵀJ   (Gauss–Newton 근사)    shape (2, 2)
hessian(x)                  JᵀJ + Σ r_i ∇²r_i (정확)     shape (2, 2)
residual_hessians(x)        [∇²r_1, ..., ∇²r_m]          shape (m, 2, 2)

constraint(x)               h(x)                         shape (p,)
constraint_jacobian(x)      A(x) = ∂h/∂x                 shape (p, 2)
constraint_hessians(x)      [∇²h_1, ..., ∇²h_p]          shape (p, 2, 2)
lagrangian_hessian(x, lam)  ∇²f + Σ lam_j ∇²h_j          shape (2, 2)
multiplier_estimate(x)      argmin_λ ||∇f + Aᵀλ||        shape (p,)

optimality(x)               수렴 정도를 숫자 하나로 (테스트와 플롯에서 사용)

라그랑지안 부호 규약:  L(x, λ) = f(x) + λᵀ h(x)
"""

import numpy as np


class LeastSquaresProblem:
    """f(x) = 0.5 ||r(x)||² (+ 선택적으로 등식 제약 h(x) = 0).

    residual, jacobian 만 있으면 최소한의 문제가 됩니다.
    (7단계에서 내부 문제를 만들 때 이렇게 씁니다.)
    """

    def __init__(self, name, residual, jacobian, residual_hessians=None, *,
                 constraint=None, constraint_jacobian=None, constraint_hessians=None,
                 x0=None, xlim=None, ylim=None, description=''):
        self.name = name
        self.description = description
        self.x0 = None if x0 is None else np.array(x0, dtype=float)
        self.xlim = xlim
        self.ylim = ylim
        self._residual = residual
        self._jacobian = jacobian
        self._residual_hessians = residual_hessians
        self._constraint = constraint
        self._constraint_jacobian = constraint_jacobian
        self._constraint_hessians = constraint_hessians

    @property
    def constrained(self):
        return self._constraint is not None

    # ---- 목적함수 쪽 -------------------------------------------------------
    def residual(self, x):
        return np.asarray(self._residual(np.asarray(x, dtype=float)), dtype=float)

    def jacobian(self, x):
        return np.asarray(self._jacobian(np.asarray(x, dtype=float)), dtype=float)

    def objective(self, x):
        r = self.residual(x)
        return 0.5 * float(r @ r)

    def gradient(self, x):
        return self.jacobian(x).T @ self.residual(x)

    def gn_hessian(self, x):
        J = self.jacobian(x)
        return J.T @ J

    def residual_hessians(self, x):
        """각 잔차의 헤시안 ∇²r_i 를 쌓은 배열, shape (m, 2, 2)."""
        if self._residual_hessians is None:
            raise NotImplementedError(f'{self.name}: 잔차 헤시안이 정의되지 않은 문제입니다')
        return np.asarray(self._residual_hessians(np.asarray(x, dtype=float)), dtype=float)

    def hessian(self, x):
        H = self.gn_hessian(x)
        for r_i, H_i in zip(self.residual(x), self.residual_hessians(x)):
            H = H + r_i * H_i
        return H

    # ---- 제약 쪽 ------------------------------------------------------------
    def constraint(self, x):
        self._require_constraint()
        return np.atleast_1d(np.asarray(self._constraint(np.asarray(x, dtype=float)), dtype=float))

    def constraint_jacobian(self, x):
        self._require_constraint()
        return np.atleast_2d(np.asarray(self._constraint_jacobian(np.asarray(x, dtype=float)), dtype=float))

    def constraint_hessians(self, x):
        """각 제약의 헤시안 ∇²h_j 를 쌓은 배열, shape (p, 2, 2)."""
        self._require_constraint()
        return np.asarray(self._constraint_hessians(np.asarray(x, dtype=float)), dtype=float)

    def lagrangian_hessian(self, x, lam):
        W = self.hessian(x)
        for lam_j, H_j in zip(np.atleast_1d(lam), self.constraint_hessians(x)):
            W = W + lam_j * H_j
        return W

    def multiplier_estimate(self, x):
        """∇f + Aᵀλ 를 가장 0에 가깝게 만드는 λ (최소제곱 추정)."""
        A = self.constraint_jacobian(x)
        return np.linalg.lstsq(A.T, -self.gradient(x), rcond=None)[0]

    def optimality(self, x):
        """unconstrained: ||∇f||∞
        constrained:   max(||h||∞, ||∇f + Aᵀλ̂||∞),  λ̂ = multiplier_estimate(x)
        """
        g = self.gradient(x)
        if not self.constrained:
            return float(np.linalg.norm(g, np.inf))
        lam = self.multiplier_estimate(x)
        stationarity = g + self.constraint_jacobian(x).T @ lam
        return float(max(np.linalg.norm(self.constraint(x), np.inf),
                         np.linalg.norm(stationarity, np.inf)))

    def _require_constraint(self):
        if not self.constrained:
            raise ValueError(f'{self.name}: 제약이 없는 문제입니다')


# ============================================================================
# 문제 정의
# ============================================================================

def _rosenbrock_residual(x):
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


def _rosenbrock_jacobian(x):
    return np.array([[-20.0 * x[0], 10.0],
                     [-1.0, 0.0]])


def _rosenbrock_residual_hessians(x):
    return np.array([[[-20.0, 0.0], [0.0, 0.0]],
                     [[0.0, 0.0], [0.0, 0.0]]])


def _unit_circle(x):
    return np.array([x[0] ** 2 + x[1] ** 2 - 1.0])


def _unit_circle_jacobian(x):
    return np.array([[2.0 * x[0], 2.0 * x[1]]])


def _unit_circle_hessians(x):
    return np.array([2.0 * np.eye(2)])


def rosenbrock():
    """r(x) = [10 (x2 − x1²),  1 − x1],  최소점 (1, 1), 최소값 0.

    좁고 휘어진 골짜기 때문에 gradient descent 가 매우 느린 대표 문제.
    잔차가 0인 해(zero-residual)라서 Gauss–Newton 이 아주 빠르다.
    """
    return LeastSquaresProblem(
        'rosenbrock', _rosenbrock_residual, _rosenbrock_jacobian,
        _rosenbrock_residual_hessians,
        x0=(-1.2, 1.0), xlim=(-2.0, 2.0), ylim=(-1.0, 3.0),
        description='Rosenbrock (unconstrained)')


# 거리 측정 위치추정: TDOA 프로젝트의 축소판
ANCHORS = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])
TRUE_POINT = np.array([1.0, 3.0])
RANGE_NOISE = np.array([0.10, -0.05, 0.08, -0.12])
MEASURED_RANGES = np.linalg.norm(TRUE_POINT - ANCHORS, axis=1) + RANGE_NOISE


def range_fit():
    """r_i(x) = ||x − a_i|| − d_i  (앵커 4개, 잡음 있는 거리 측정).

    잡음 때문에 최적점에서도 잔차가 0이 아니다(nonzero-residual).
    그래서 Gauss–Newton 의 JᵀJ 와 정확한 헤시안이 서로 다르다.
    x 가 앵커와 정확히 겹치면 미분이 정의되지 않는다.
    """
    def residual(x):
        return np.linalg.norm(x - ANCHORS, axis=1) - MEASURED_RANGES

    def jacobian(x):
        offsets = x - ANCHORS
        return offsets / np.linalg.norm(offsets, axis=1)[:, None]

    def residual_hessians(x):
        hessians = []
        for a in ANCHORS:
            d = np.linalg.norm(x - a)
            u = (x - a) / d
            hessians.append((np.eye(2) - np.outer(u, u)) / d)
        return np.array(hessians)

    return LeastSquaresProblem(
        'range_fit', residual, jacobian, residual_hessians,
        x0=(3.0, 0.5), xlim=(-0.5, 4.5), ylim=(-0.5, 4.5),
        description='Range localization (unconstrained, nonzero residual)')


CIRCLE_FIT_A = np.array([[1.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
CIRCLE_FIT_B = np.array([2.0, 3.0, 3.0])


def circle_fit():
    """r(x) = A x − b,  제약 x1² + x2² = 1.

    목적함수는 선형 최소제곱(이차식)이고, 제약 없는 해는 (2, 1)로 원 밖에 있다.
    해를 단위원 위로 끌어당기는 가장 단순한 constrained 문제.
    """
    return LeastSquaresProblem(
        'circle_fit',
        lambda x: CIRCLE_FIT_A @ x - CIRCLE_FIT_B,
        lambda x: CIRCLE_FIT_A,
        lambda x: np.zeros((3, 2, 2)),
        constraint=_unit_circle, constraint_jacobian=_unit_circle_jacobian,
        constraint_hessians=_unit_circle_hessians,
        x0=(-0.5, 1.5), xlim=(-1.8, 2.5), ylim=(-1.8, 2.0),
        description='Linear least squares on the unit circle (constrained)')


def circle_rosenbrock():
    """Rosenbrock 잔차,  제약 x1² + x2² = 1.

    골짜기 y = x² 가 원과 두 점에서 만나서 국소 최소가 두 개 있다.
      전역 최소 ≈ ( 0.786, 0.618),  f ≈ 0.023
      국소 최소 ≈ (−0.786, 0.618),  f ≈ 1.59
    시작점에 따라 어느 쪽으로 가는지 달라진다. (--x0 -1.2 1 로 실험해 보세요)
    """
    return LeastSquaresProblem(
        'circle_rosenbrock', _rosenbrock_residual, _rosenbrock_jacobian,
        _rosenbrock_residual_hessians,
        constraint=_unit_circle, constraint_jacobian=_unit_circle_jacobian,
        constraint_hessians=_unit_circle_hessians,
        x0=(1.5, -0.5), xlim=(-1.6, 1.8), ylim=(-1.2, 1.8),
        description='Rosenbrock on the unit circle (constrained, two local minima)')


PROBLEMS = {
    'rosenbrock': rosenbrock,
    'range_fit': range_fit,
    'circle_fit': circle_fit,
    'circle_rosenbrock': circle_rosenbrock,
}


def get_problem(name):
    if name not in PROBLEMS:
        raise ValueError(f'알 수 없는 문제: {name}  (가능: {", ".join(PROBLEMS)})')
    return PROBLEMS[name]()
