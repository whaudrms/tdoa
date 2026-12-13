"""1단계: Gauss–Newton

목표
----
f(x) = 0.5·||r(x)||² 를 Gauss–Newton 으로 푼다.

    g = Jᵀr
    (JᵀJ) Δx = −g
    x ← x + Δx            (스텝 크기 조절 없음: 항상 full step)

규칙
----
- 정지 조건: ||g||∞ ≤ tol  →  Result(x, history, converged=True) 반환
- max_iter 번 갱신해도 정지 조건을 못 맞추면 converged=False 로 반환 (예외 X)
- history 에는 x0 와 매 갱신 후의 x 를 순서대로 담는다.  반드시 .copy() 로!
- 입력 x0 를 바꾸면 안 된다.

쓸 수 있는 것
------------
problem.residual(x), problem.jacobian(x)        (practice/problems.py 맨 위 표 참고)
A.T,  A @ B,  np.linalg.solve(A, b),  np.linalg.norm(v, np.inf)

확인
----
python3 -m unittest practice.test_practice.Stage1 -v
python3 -m practice.plot --problem rosenbrock --solvers gauss_newton
"""

import numpy as np

from practice.common import Result


def solve(problem, x0, tol=1e-8, max_iter=100):            
    x = np.array(x0, dtype=float)       # 새 배열로 복사 (x0 를 건드리지 않기 위해)
    history = [x.copy()]

    for k in range(max_iter):
        r = problem.residual(x)          # shape (m,)
        J = problem.jacobian(x)          # shape (m, 2)

        g = J.T @ r                        #(1): 기울기 Jᵀr gradient 
        if np.linalg.norm(g, np.inf) <= tol:
            return Result(x, history, converged=True)

        dx = np.linalg.solve(J.T @ J, -g)                   # (2): (JᵀJ) dx = −g 풀기.  np.linalg.inv 는 쓰지 마세요
        x = x+dx                                            # (3): 갱신

        history.append(x.copy())

    # max_iter 번 갱신한 뒤의 x 가 정지 조건을 만족하는지 마지막으로 확인
    converged = np.linalg.norm(problem.gradient(x), np.inf) <= tol
    return Result(x, history, converged=bool(converged))