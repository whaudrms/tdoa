"""4단계: Levenberg–Marquardt

목표
----
Gauss–Newton 에 damping 을 더한다.  line search 대신 "수락/거절" 로 스텝을 조절한다.

    (JᵀJ + damping·I) Δx = −Jᵀr

    f(x + Δx) ≤ f(x)  이면  수락: x ← x + Δx,   damping ← damping / 10,  history 에 추가
                      아니면  거절: x 그대로,    damping ← damping · 10

damping 이 크면 짧은 gradient descent 스텝, 작으면 Gauss–Newton 스텝이 된다.

규칙
----
- 정지 조건: ||Jᵀr||∞ ≤ tol  →  converged=True
- max_iter 는 "시도 횟수" (수락 + 거절 모두 센다).  다 쓰면 converged=False
- history 에는 수락된 x 만 담는다.  그래서 f(history[k]) 는 감소하는 수열이 된다.
- 수락 조건은 < 가 아니라 ≤ 이다.  (생각해 볼 것: 해 근처에서 < 를 쓰면 무슨 일이?)

힌트
----
f(x) 를 변수에 저장해 두면 매 시도마다 다시 계산하지 않아도 된다.
수락했을 때만 그 저장값을 바꾸면 된다.

확인
----
python3 -m unittest practice.test_practice.Stage4 -v
python3 -m practice.plot --problem rosenbrock
"""
import numpy as np

from practice.common import Result


def solve(problem, x0, tol=1e-8, max_iter=200, damping=1e-3):
    x = np.array(x0, dtype=float)       # 새 배열로 복사 (x0 를 건드리지 않기 위해)
    history = [x.copy()]
    f = problem.objective(x)                 # 현재 f 를 저장해 둔다

    for k in range(max_iter):
        r = problem.residual(x)          # shape (m,)
        J = problem.jacobian(x)          # shape (m, 2)

        g = J.T @ r                        #(1): 기울기 Jᵀr  = gradient
        if np.linalg.norm(g, np.inf) <= tol:
            return Result(x, history, converged=True)

        dx = np.linalg.solve(J.T @ J + damping * np.eye(len(x)), -g)    # (2): (JᵀJ) dx = −g 풀기. Hssian 근사
        
        f_trial = problem.objective(x + dx)
        if f_trial <= f:                     # 수락
            x = x+dx                                            # (3): 갱신
            f = f_trial                      # 저장해 둔 f 도 갱신
            damping = damping / 10           # 줄이기
            history.append(x.copy())
        else:                                # 거절: x 는 그대로
            damping = damping * 10           # 키우기

    # max_iter 번 갱신한 뒤의 x 가 정지 조건을 만족하는지 마지막으로 확인
    converged = np.linalg.norm(problem.gradient(x), np.inf) <= tol
    return Result(x, history, converged=bool(converged))



