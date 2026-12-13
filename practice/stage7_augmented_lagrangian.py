"""7단계: Augmented Lagrangian (내부 문제를 앞 단계 솔버로 풀기)

목표
----
    L_A(x; λ, μ) = f(x) + λᵀh(x) + (μ/2)·||h(x)||²

f = 0.5·||r||² 이므로 식을 정리하면

    L_A = 0.5 · || [ r(x) ;  √μ·(h(x) + λ/μ) ] ||²  −  ||λ||²/(2μ)

마지막 항은 x 와 무관한 상수다.  즉 내부 문제도 "최소제곱 문제" 이므로
잔차를 이어 붙인 새 LeastSquaresProblem 을 만들어서 앞 단계 솔버로 그대로 풀 수 있다.

바깥 반복:
    1. inner = make_inner_problem(problem, λ, μ)
    2. x = inner_solver(inner, x, tol=tol).x               (현재 x 에서 warm start)
    3. λ ← λ + μ·h(x)
    4. ||h(x)||∞ 가 직전 바깥 반복 값의 0.25 배보다 크면  μ ← 10·μ

규칙
----
make_inner_problem(problem, lam, mu)  →  LeastSquaresProblem
- residual, jacobian, residual_hessians 를 모두 정의한다 (Newton 내부 솔버가 헤시안을 쓰므로)
    잔차:        [ r(x) ;  √μ·(h(x) + λ/μ) ]
    야코비안:    [ J(x) ;  √μ·A(x) ]
    잔차 헤시안: [ ∇²r_1 ... ∇²r_m ;  √μ·∇²h_1 ... √μ·∇²h_p ]

solve(problem, x0, ..., inner_solver=None)
- inner_solver 가 None 이면 3단계 Newton 의 solve 를 쓴다.
- 초기 λ = 0
- 정지 조건: kkt_error(problem, x, lam) ≤ tol  →  converged=True, lam 포함
- history: x0 로 시작해서, 매 내부 풀이의 history 를 첫 원소(= 시작점, 중복)만 빼고 이어 붙인다.
- max_iter 는 바깥 반복 횟수.

힌트
----
from practice.problems import LeastSquaresProblem
from practice.stage3_newton import solve as newton_solve
from practice.stage5_sqp import kkt_error
np.concatenate, np.vstack,  list.extend
함수 안에서 def 로 만든 함수는 바깥 변수(problem, lam, mu)를 기억한다 (closure).

생각해 볼 것
------------
1. inner_solver 를 4단계 LM 으로 바꾸면 circle_fit 에서 반복 수가 어떻게 될까?
   circle_rosenbrock 에서는?  두 문제에서 내부 잔차의 크기를 비교해 보세요.
   (힌트: problems.py 의 hessian 과 gn_hessian 은 Σ r_i ∇²r_i 항만큼 다르다)
2. 기본 tol 이 1e-8 이 아니라 1e-6 인 이유:  tol=1e-8 로 돌리고 내부 Newton 의 α 를 출력해 보세요.
   f ≈ 2.4 일 때 f(x+αd) − f(x) 가 부동소수점으로 구분 가능한 크기인지 생각해 보세요.

확인
----
python -m unittest practice.test_practice.Stage7 -v
python -m practice.plot --problem circle_fit
"""

import numpy as np

from practice.common import Result
from practice.problems import LeastSquaresProblem


def make_inner_problem(problem, lam, mu):
    raise NotImplementedError('7단계 make_inner_problem 을 구현하고 이 줄을 지우세요')

    s = np.sqrt(mu)

    def residual(x):
        return None          # TODO

    def jacobian(x):
        return None          # TODO

    def residual_hessians(x):
        return None          # TODO

    return LeastSquaresProblem(problem.name + '_inner', residual, jacobian, residual_hessians)


def solve(problem, x0, tol=1e-6, max_iter=50, mu=10.0, inner_solver=None):
    raise NotImplementedError('7단계 solve 를 구현하고 이 줄을 지우세요')
