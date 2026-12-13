"""솔버 목록.  플롯과 채점 스크립트가 이 표를 보고 솔버를 찾습니다."""

from practice import (
    stage1_gauss_newton,
    stage2_gradient_descent,
    stage3_newton,
    stage4_levenberg_marquardt,
    stage5_sqp,
    stage6_sqp_merit,
    stage7_augmented_lagrangian,
)

# name: (단계, 'unconstrained' | 'constrained', solve 함수)
SOLVERS = {
    'gauss_newton':          (1, 'unconstrained', stage1_gauss_newton.solve),
    'gradient_descent':      (2, 'unconstrained', stage2_gradient_descent.solve),
    'newton':                (3, 'unconstrained', stage3_newton.solve),
    'levenberg_marquardt':   (4, 'unconstrained', stage4_levenberg_marquardt.solve),
    'sqp':                   (5, 'constrained', stage5_sqp.solve),
    'sqp_merit':             (6, 'constrained', stage6_sqp_merit.solve),
    'augmented_lagrangian':  (7, 'constrained', stage7_augmented_lagrangian.solve),
}


def solvers_for(problem):
    kind = 'constrained' if problem.constrained else 'unconstrained'
    return [name for name, (_, k, _) in SOLVERS.items() if k == kind]
