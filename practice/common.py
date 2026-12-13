"""솔버가 돌려주는 결과 형식.  (제공 코드: 수정하지 마세요)"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Result:
    """모든 솔버는 이 형태로 결과를 돌려줍니다.

    사용 예:
        return Result(x, history, converged=True)               # unconstrained
        return Result(x, history, converged=True, lam=lam)      # constrained
    """
    x: np.ndarray                      # 최종 해
    history: List[np.ndarray]          # [x0, x1, ..., x_final]  받아들인 iterate 만, 각각 복사본
    converged: bool                    # 정지 조건을 만족했으면 True
    lam: Optional[np.ndarray] = None   # (constrained) 최종 라그랑주 승수 λ

    @property
    def iterations(self):
        return len(self.history) - 1
