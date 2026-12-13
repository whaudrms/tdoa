"""채점 스크립트.  (제공 코드: 수정하지 마세요)

정답은 scipy 로 구한 해와 비교합니다.  아직 구현하지 않은 단계는 skip 으로 표시됩니다.

    python -m unittest practice.test_practice -v            # 전체
    python -m unittest practice.test_practice.Stage1 -v     # 1단계만
"""

import unittest

import numpy as np
from scipy.optimize import least_squares, minimize

from practice.common import Result
from practice.problems import get_problem


def scipy_unconstrained(problem, x0):
    sol = least_squares(problem.residual, x0, jac=problem.jacobian,
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return sol.x


def scipy_constrained(problem, x0):
    sol = minimize(problem.objective, x0, jac=problem.gradient, method='SLSQP',
                   constraints=[{'type': 'eq', 'fun': problem.constraint,
                                 'jac': problem.constraint_jacobian}],
                   options={'ftol': 1e-14, 'maxiter': 500})
    return sol.x, problem.multiplier_estimate(sol.x)


class StageTest(unittest.TestCase):
    """공통 도우미.  미구현(NotImplementedError)이면 skip."""

    def call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as exc:
            self.skipTest(f'미구현: {exc}')

    def check_format(self, result, x0):
        self.assertIsInstance(result, Result, 'Result(x, history, converged) 로 반환하세요')
        self.assertIsInstance(result.history, list, 'history 는 list 여야 합니다')
        self.assertGreaterEqual(len(result.history), 1)
        np.testing.assert_allclose(result.history[0], x0, err_msg='history[0] 은 x0 여야 합니다')
        np.testing.assert_allclose(result.history[-1], result.x,
                                   err_msg='history[-1] 은 최종 x 여야 합니다')
        self.assertEqual(len({id(h) for h in result.history}), len(result.history),
                         'history 에 같은 배열 객체가 여러 번 들어 있습니다.  append 할 때 .copy() 를 했나요?')
        self.assertTrue(all(h is not result.x for h in result.history[:-1]),
                        'history 원소가 최종 x 와 같은 객체입니다.  x += dx 처럼 제자리 수정 후 복사 없이 넣었나요?')
        if len(result.history) >= 2:
            self.assertFalse(np.allclose(result.history[0], result.history[1]),
                             'history[0] 과 history[1] 이 같습니다.  갱신한 x 를 넣었나요?')

    def check_unconstrained(self, solve, problem_name, x0=None, atol=1e-6, **kwargs):
        problem = get_problem(problem_name)
        x0 = problem.x0 if x0 is None else np.array(x0, dtype=float)
        x0_before = x0.copy()
        result = self.call(solve, problem, x0, **kwargs)
        np.testing.assert_array_equal(x0, x0_before, err_msg='입력 x0 를 수정하면 안 됩니다')
        self.check_format(result, x0)
        self.assertTrue(result.converged, f'{problem_name}: converged=False ({result.iterations} 회 반복)')
        np.testing.assert_allclose(result.x, scipy_unconstrained(problem, x0), atol=atol,
                                   err_msg=f'{problem_name}: scipy 해와 다릅니다')
        return problem, result

    def check_constrained(self, solve, problem_name, x0=None, tol=1e-8, **kwargs):
        problem = get_problem(problem_name)
        x0 = problem.x0 if x0 is None else np.array(x0, dtype=float)
        result = self.call(solve, problem, x0, **kwargs)
        self.check_format(result, x0)
        self.assertTrue(result.converged, f'{problem_name}: converged=False ({result.iterations} 회 반복)')
        self.assertIsNotNone(result.lam, 'constrained 솔버는 Result(..., lam=lam) 으로 승수도 반환하세요')
        x_ref, lam_ref = scipy_constrained(problem, x0)
        atol = max(1e-6, 10 * tol)
        np.testing.assert_allclose(result.x, x_ref, atol=atol, err_msg=f'{problem_name}: scipy 해와 다릅니다')
        np.testing.assert_allclose(result.lam, lam_ref, atol=100 * atol,
                                   err_msg=f'{problem_name}: 라그랑주 승수가 다릅니다 (부호 규약 L = f + λᵀh)')
        self.assertLessEqual(np.abs(problem.constraint(result.x)).max(), tol, '제약 h(x)=0 을 만족하지 않습니다')
        return problem, result

    def assert_stops_at_first_converged(self, problem, result, tol):
        """정지 조건을 처음 만족한 x 에서 바로 멈췄는지 확인 (마지막 직전 x 들은 조건을 만족하면 안 됨)."""
        early = [k for k, x in enumerate(result.history[:-1]) if problem.optimality(x) <= tol]
        if early:
            self.fail(f'{early[0]}번째 반복에서 이미 ||∇f||∞ ≤ tol 인데 {result.iterations}번까지 계속 돌았습니다.  '
                      '루프 안에서 정지 조건을 확인했나요?')

    def assert_monotone(self, problem, history, message):
        values = [problem.objective(x) for x in history]
        increases = [k for k in range(1, len(values)) if values[k] > values[k - 1] + 1e-15 * abs(values[k - 1])]
        self.assertFalse(increases, f'{message}: f 가 증가한 반복이 있습니다 (예: {increases[:5]})')


class Stage1(StageTest):
    from practice.stage1_gauss_newton import solve as solve

    def test_rosenbrock_zero_residual_fast(self):
        _, result = self.check_unconstrained(Stage1.solve, 'rosenbrock')
        self.assertLessEqual(result.iterations, 5, '잔차가 0인 문제에서 GN 은 몇 번 만에 수렴해야 할까요?')

    def test_range_fit(self):
        problem, result = self.check_unconstrained(Stage1.solve, 'range_fit')
        self.assert_stops_at_first_converged(problem, result, tol=1e-8)

    def test_max_iter_is_respected(self):
        problem = get_problem('rosenbrock')
        result = self.call(Stage1.solve, problem, problem.x0, max_iter=1)
        self.check_format(result, problem.x0)
        self.assertEqual(result.iterations, 1)
        self.assertFalse(result.converged)


class Stage2(StageTest):
    from practice.stage2_gradient_descent import backtracking as backtracking, solve as solve

    def test_backtracking_returns_first_armijo_step(self):
        problem = get_problem('rosenbrock')
        x = problem.x0
        g = problem.gradient(x)
        d = -g
        c1 = 1e-4
        alpha = self.call(Stage2.backtracking, problem, x, d, c1=c1)

        def armijo(a):
            return problem.objective(x + a * d) <= problem.objective(x) + c1 * a * (g @ d)

        self.assertTrue(armijo(alpha), '반환한 α 가 Armijo 조건을 만족하지 않습니다')
        self.assertLess(alpha, 1.0)
        self.assertFalse(armijo(2 * alpha), '더 큰 α 가 이미 조건을 만족합니다.  처음 통과한 α 를 반환하세요')

    def test_backtracking_uses_shrink_argument(self):
        problem = get_problem('rosenbrock')
        x = problem.x0
        d = -problem.gradient(x)
        alpha = self.call(Stage2.backtracking, problem, x, d, shrink=0.1)
        exponent = np.log10(alpha)
        self.assertAlmostEqual(exponent, round(exponent), places=9,
                               msg=f'shrink=0.1 이면 α 는 1, 0.1, 0.01, ... 중 하나여야 하는데 {alpha} 입니다.  '
                                   'shrink 인자를 쓰고 있나요?')

    def test_range_fit(self):
        problem, result = self.check_unconstrained(Stage2.solve, 'range_fit', atol=1e-5)
        self.assert_stops_at_first_converged(problem, result, tol=1e-6)

    def test_rosenbrock_monotone(self):
        problem = get_problem('rosenbrock')
        result = self.call(Stage2.solve, problem, problem.x0, max_iter=500)
        self.check_format(result, problem.x0)
        self.assertEqual(result.iterations, 500)
        self.assertFalse(result.converged)
        self.assert_monotone(problem, result.history, 'gradient descent')


class Stage3(StageTest):
    from practice.stage3_newton import make_positive_definite as make_pd, solve as solve

    def test_make_positive_definite(self):
        H_good = np.array([[2.0, 0.5], [0.5, 1.0]])
        H_bad = np.array([[1.0, 0.0], [0.0, -3.0]])
        np.testing.assert_allclose(self.call(Stage3.make_pd, H_good), H_good,
                                   err_msg='이미 양의 정부호인 행렬은 그대로 반환하세요')
        bad_copy = H_bad.copy()
        fixed = Stage3.make_pd(H_bad)
        np.testing.assert_array_equal(H_bad, bad_copy, err_msg='입력 H 를 직접 수정하면 안 됩니다')
        self.assertAlmostEqual(np.linalg.eigvalsh(fixed).min(), 1e-6, delta=1e-9)

    def test_rosenbrock(self):
        problem, result = self.check_unconstrained(Stage3.solve, 'rosenbrock')
        self.assertLessEqual(result.iterations, 50)
        self.assert_monotone(problem, result.history, 'Newton + line search')

    def test_range_fit(self):
        problem, result = self.check_unconstrained(Stage3.solve, 'range_fit')
        self.assert_stops_at_first_converged(problem, result, tol=1e-8)


class Stage4(StageTest):
    from practice.stage4_levenberg_marquardt import solve as solve

    def test_rosenbrock(self):
        problem, result = self.check_unconstrained(Stage4.solve, 'rosenbrock')
        self.assert_monotone(problem, result.history, 'LM (수락된 스텝만 history 에)')

    def test_range_fit(self):
        problem, result = self.check_unconstrained(Stage4.solve, 'range_fit')
        self.assert_monotone(problem, result.history, 'LM (수락된 스텝만 history 에)')
        self.assert_stops_at_first_converged(problem, result, tol=1e-8)

    def test_large_initial_damping_adapts(self):
        self.check_unconstrained(Stage4.solve, 'rosenbrock', damping=1e6)


class Stage5(StageTest):
    from practice.stage5_sqp import solve_kkt as solve_kkt, kkt_error as kkt_error, solve as solve

    def test_solve_kkt(self):
        W = np.array([[3.0, 1.0], [1.0, 2.0]])
        A = np.array([[1.0, -2.0]])
        g = np.array([0.5, -1.0])
        h = np.array([0.3])
        dx, lam = self.call(Stage5.solve_kkt, W, A, g, h)
        self.assertEqual(np.shape(dx), (2,))
        self.assertEqual(np.shape(lam), (1,))
        np.testing.assert_allclose(W @ dx + A.T @ lam, -g, atol=1e-12, err_msg='첫 번째 블록 행 W dx + Aᵀλ = −g')
        np.testing.assert_allclose(A @ dx, -h, atol=1e-12, err_msg='두 번째 블록 행 A dx = −h')

    def test_kkt_error(self):
        problem = get_problem('circle_fit')
        x = np.array([0.6, 0.9])
        lam = np.array([1.5])
        expected = max(abs(problem.constraint(x)).max(),
                       abs(problem.gradient(x) + problem.constraint_jacobian(x).T @ lam).max())
        self.assertAlmostEqual(self.call(Stage5.kkt_error, problem, x, lam), expected)

    def test_circle_fit(self):
        self.check_constrained(Stage5.solve, 'circle_fit')

    def test_circle_rosenbrock(self):
        self.check_constrained(Stage5.solve, 'circle_rosenbrock')


class Stage6(StageTest):
    from practice.stage6_sqp_merit import solve as solve

    def test_far_start_where_plain_sqp_fails(self):
        self.check_constrained(Stage6.solve, 'circle_fit', x0=(-1.2, -0.5))

    def test_circle_fit(self):
        self.check_constrained(Stage6.solve, 'circle_fit')

    def test_circle_rosenbrock(self):
        self.check_constrained(Stage6.solve, 'circle_rosenbrock')


class Stage7(StageTest):
    from practice.stage7_augmented_lagrangian import make_inner_problem as make_inner, solve as solve

    def test_inner_problem_is_augmented_lagrangian(self):
        problem = get_problem('circle_rosenbrock')
        lam, mu = np.array([0.7]), 10.0
        inner = self.call(Stage7.make_inner, problem, lam, mu)
        x = np.array([0.3, -0.8])
        h = problem.constraint(x)
        expected = problem.objective(x) + lam @ h + 0.5 * mu * h @ h + lam @ lam / (2 * mu)
        self.assertAlmostEqual(inner.objective(x), expected, places=10,
                               msg='0.5||[r; √μ(h+λ/μ)]||² 가 L_A + ||λ||²/(2μ) 와 같아야 합니다')
        grad_LA = problem.gradient(x) + problem.constraint_jacobian(x).T @ (lam + mu * h)
        np.testing.assert_allclose(inner.gradient(x), grad_LA, atol=1e-10)
        hess_LA = problem.lagrangian_hessian(x, lam + mu * h) + mu * problem.constraint_jacobian(x).T @ problem.constraint_jacobian(x)
        np.testing.assert_allclose(inner.hessian(x), hess_LA, atol=1e-10,
                                   err_msg='residual_hessians 를 확인하세요')

    def test_circle_fit(self):
        self.check_constrained(Stage7.solve, 'circle_fit', tol=1e-6)

    def test_circle_rosenbrock(self):
        self.check_constrained(Stage7.solve, 'circle_rosenbrock', tol=1e-6)


if __name__ == '__main__':
    unittest.main()
