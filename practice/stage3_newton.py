"""3단계: Newton + line search

목표
----
정확한 헤시안 H = ∇²f 를 쓰는 Newton 방향.  H 가 양의 정부호가 아니면 고쳐서 쓴다.

    H̃ = make_positive_definite(H)
    H̃ d = −∇f
    α = backtracking(problem, x, d)      ← 2단계 함수를 import 해서 재사용
    x ← x + α d

make_positive_definite 은 6단계(SQP)에서도 다시 쓴다.

규칙
----
make_positive_definite(H, min_eig=1e-6)
- H 의 가장 작은 고유값 λ_min 이 min_eig 보다 작으면  H + (min_eig − λ_min)·I  반환
- 아니면 H 를 그대로 반환 (입력 H 를 직접 수정하지 말 것)

solve(problem, x0, ...)
- 정지 조건, max_iter, history 규칙은 1·2단계와 같다.

힌트
----
problem.hessian(x),  np.linalg.eigvalsh(H)  (대칭 행렬 고유값, 오름차순),  np.eye(n)
from practice.stage2_gradient_descent import backtracking

생각해 볼 것
------------
왜 H 를 고치지 않으면 d 가 하강 방향이 아닐 수 있을까?  ∇fᵀd = −∇fᵀH⁻¹∇f 의 부호를 보세요.

확인
----
python3 -m unittest practice.test_practice.Stage3 -v
python3 -m practice.plot --problem range_fit
"""

import numpy as np

from practice.common import Result
from practice.stage2_gradient_descent import backtracking


def make_positive_definite(H, min_eig=1e-6):
    lam_min = np.linalg.eigvalsh(H)[0]  # H 의 가장 작은 고유값 λ_min
    if lam_min < min_eig:
        return H + (min_eig - lam_min) * np.eye(H.shape[0])  # H + (min_eig − λ_min)·I
    else:
        return H  # H 를 그대로 반환


def solve(problem, x0, tol=1e-8, max_iter=200):
   
    x = np.array(x0, dtype=float)       # 새 배열로 복사 (x0 를 건드리지 않기 위해)
    history = [x.copy()]

    for k in range(max_iter):
        g = problem.gradient(x)          
        H = problem.hessian(x)          

        if np.linalg.norm(g, np.inf) <= tol:
            return Result(x, history, converged=True)

        H_pd = make_positive_definite(H)  # H 를 양의 정부호로 고치기
        d = np.linalg.solve(H_pd, -g)         # (1): H̃ dx = −g 풀기.  np.linalg.inv 는 쓰지 마세요
        alpha = backtracking(problem, x, d)  # (2): 기울기 계산, 정지 조건 확인
        x = x + alpha * d                    # (3): 갱신

        history.append(x.copy())

    converged = np.linalg.norm(problem.gradient(x), np.inf) <= tol
    return Result(x, history, converged=bool(converged))