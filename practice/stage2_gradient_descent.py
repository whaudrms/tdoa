"""2단계: Gradient descent + backtracking line search

목표
----
방향 d = −∇f,  스텝 크기 α 는 backtracking 으로 정한다.

    Armijo 조건:  f(x + α d) ≤ f(x) + c1 · α · ∇f(x)ᵀd

    α = alpha0 에서 시작해서 조건을 만족할 때까지 α ← shrink · α

backtracking 은 3단계(Newton)에서도 그대로 다시 쓴다.  그래서 함수로 따로 뺀다.

규칙
----
backtracking(problem, x, d, ...)
- d 는 하강 방향이라고 가정한다 (∇fᵀd < 0).
- 조건을 만족하는 첫 α 를 반환한다.  (1, 0.5, 0.25, ... 순서로 시도했을 때 처음 통과한 값)
- max_halvings 번 줄여도 실패하면 RuntimeError 를 던진다.

solve(problem, x0, ...)
- 정지 조건: ||∇f||∞ ≤ tol  →  converged=True
- max_iter 번 갱신해도 못 맞추면 converged=False (예외 X)
- history 규칙은 1단계와 같다.

힌트
----
problem.objective(x), problem.gradient(x)
루프 안에서 같은 값을 여러 번 계산하지 않도록 f(x), ∇f(x)ᵀd 는 루프 밖에서 한 번만 구하세요.

확인
----
python3 -m unittest practice.test_practice.Stage2 -v
python3 -m practice.plot --problem rosenbrock --solvers gauss_newton gradient_descent
"""

import numpy as np

from practice.common import Result


def backtracking(problem, x, d, alpha0=1.0, c1=1e-4, shrink=0.5, max_halvings=60):
    alpha = alpha0
    f0 = problem.objective(x)
    slope = problem.gradient(x).T @ d  # TODO: f0 = f(x),  slope = ∇f(x)ᵀd  를 먼저 구한다
    
    for _ in range(max_halvings):
       
        if problem.objective(x + alpha * d) <= f0 + c1 * alpha * slope:  #  α = alpha0 부터 max_halvings 번까지
                                                                        # Armijo 조건을 만족하면 α 반환
                                                                        # 아니면 α 를 줄인다
                                                                        # 끝까지 실패하면 RuntimeError
            return alpha
        alpha = alpha * shrink
    raise RuntimeError("backtracking line search failed")


def solve(problem, x0, tol=1e-6, max_iter=20000):

    x = np.array(x0, dtype=float)
    history = [x.copy()]

    for k in range(max_iter):
        
        g = problem.gradient(x) 
        if np.linalg.norm(g, np.inf) <= tol:
            return Result(x, history, converged=True)
        
        d = -g                               # 하강 방향
        alpha = backtracking(problem, x, d)  # 기울기 계산, 정지 조건 확인
        x= x+alpha*d                        # 방향 d,  스텩 α = backtracking(...),  갱신
        history.append(x.copy())            # history 에 추가
        pass

    converged = np.linalg.norm(problem.gradient(x), np.inf) <= tol
    return Result(x, history, converged=bool(converged))
