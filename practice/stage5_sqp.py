"""5단계: SQP (등식 제약, full step)

목표
----
minimize f(x)  s.t.  h(x) = 0  를 KKT 시스템을 반복해서 푸는 방식으로 푼다.
라그랑지안 부호 규약:  L(x, λ) = f(x) + λᵀh(x)

    W = ∇²ₓₓL(x, λ),   A = ∂h/∂x,   g = ∇f,   h = h(x)

    [ W   Aᵀ ] [ Δx ]   [ −g ]
    [ A   0  ] [ λ⁺ ] = [ −h ]

    x ← x + Δx,   λ ← λ⁺            (스텝 크기 조절 없음)

이 단계의 세 함수는 6·7단계에서 다시 쓴다.

규칙
----
solve_kkt(W, A, g, h)  →  (dx, lam_new)
- 위 블록 행렬을 만들어 한 번에 풀고, 앞 n 개를 dx, 나머지 p 개를 lam_new 로 나눠 반환

kkt_error(problem, x, lam)  →  float
- max( ||h(x)||∞ ,  ||∇f(x) + A(x)ᵀλ||∞ )

solve(problem, x0, ...)
- 초기 λ = 0  (길이 p = 제약 개수)
- 정지 조건: kkt_error(problem, x, lam) ≤ tol  →  Result(x, history, converged=True, lam=lam)
- max_iter, history 규칙은 앞 단계와 같다.  반환할 때 lam 도 꼭 넣을 것.

힌트
----
problem.lagrangian_hessian(x, lam), problem.constraint(x), problem.constraint_jacobian(x)
np.block([[W, A.T], [A, np.zeros((p, p))]]),  np.concatenate([a, b]),  sol[:n], sol[n:]
n = len(x),  p = len(h)

생각해 볼 것
------------
python -m practice.plot --problem circle_fit --x0 -1.2 -0.5   를 돌려 보세요.  왜 수렴하지 못할까?

확인
----
python -m unittest practice.test_practice.Stage5 -v
python -m practice.plot --problem circle_fit --solvers sqp
"""

import numpy as np

from practice.common import Result


def solve_kkt(W, A, g, h):
    n, p = len(g), len(h)
    K = np.block([[W,   None],               # TODO: 오른쪽 위 블록은 Aᵀ
                  [None, np.zeros((p, p))]])  # TODO: 왼쪽 아래 블록은 A
    rhs = np.concatenate([None, None])        # TODO: [−g ; −h] 를 이어 붙인 길이 n+p 벡터
    sol = np.linalg.solve(K, rhs)             # 길이 n+p
    return None, None                         # TODO: 앞 n 개 = dx,  뒤 p 개 = λ⁺

def kkt_error(problem, x, lam):
    raise NotImplementedError('5단계 kkt_error 를 구현하고 이 줄을 지우세요')


def solve(problem, x0, tol=1e-8, max_iter=100):
    raise NotImplementedError('5단계 solve 를 구현하고 이 줄을 지우세요')
