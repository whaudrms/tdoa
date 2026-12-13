"""6단계: SQP + ℓ1 merit function line search

목표
----
5단계 SQP 는 시작점이 멀면 발산한다.  merit function 으로 스텝 크기를 조절해서 고친다.

매 반복:
    1. W = make_positive_definite(∇²ₓₓL(x, λ))            ← 3단계 함수
    2. dx, λ⁺ = solve_kkt(W, A, g, h)                      ← 5단계 함수
    3. μ = max(1, 2·||λ⁺||∞)                                (penalty 계수)
    4. merit:     φ(z) = f(z) + μ·||h(z)||₁
       방향미분:  D = gᵀdx − μ·||h||₁                       (D < 0 이 보장됨)
    5. backtracking:  φ(x + α dx) ≤ φ(x) + c1·α·D  를 만족하는 첫 α  (1, 0.5, 0.25, ...)
       60 번 줄여도 실패하면 RuntimeError
    6. x ← x + α dx,   λ ← λ⁺

규칙
----
- 초기 λ = 0
- 정지 조건: kkt_error(problem, x, lam) ≤ tol  →  converged=True, lam 포함해서 반환
- max_iter, history 규칙은 앞 단계와 같다.

힌트
----
from practice.stage3_newton import make_positive_definite
from practice.stage5_sqp import solve_kkt, kkt_error
np.linalg.norm(v, 1)
2단계 backtracking 은 f 를 쓰므로 그대로는 못 쓴다.  φ 용 루프를 직접 짜세요.

생각해 볼 것
------------
3번에서 μ 를 max(μ, 2·||λ⁺||∞) 처럼 "줄어들지 않게" 바꾸면
--x0 -1.2 -0.5 에서 어떻게 될까?  매 반복의 α 와 μ 를 출력해 보세요.  (키워드: Maratos effect)

확인
----
python -m unittest practice.test_practice.Stage6 -v
python -m practice.plot --problem circle_fit --x0 -1.2 -0.5
"""

import numpy as np

from practice.common import Result


def solve(problem, x0, tol=1e-8, max_iter=200, c1=1e-4):
    raise NotImplementedError('6단계 solve 를 구현하고 이 줄을 지우세요')
