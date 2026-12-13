# 솔버 구현 과제

2변수 최소제곱 문제를 대상으로 최적화 솔버 7개를 직접 구현하는 과제입니다.
수식은 이미 안다고 가정하고, **수식을 numpy 코드로 옮기는 연습**에 집중합니다.

```
minimize   f(x) = 0.5 · ||r(x)||²        x ∈ R²
subject to h(x) = 0                      (constrained 문제만)
```

## 폴더 구성

| 파일 | 내용 | 수정 |
|---|---|---|
| `stage1_gauss_newton.py` ~ `stage7_augmented_lagrangian.py` | **과제.** 단계별 솔버 뼈대 | ✏️ 직접 구현 |
| `problems.py` | 문제 4개와 r, J, ∇f, ∇²f, h, A 등의 계산 | 읽기만 |
| `common.py` | 솔버가 반환하는 `Result` 형식 | 읽기만 |
| `test_practice.py` | 채점 (scipy 해와 비교) | 읽기만 |
| `plot.py` | 실행 결과 그리기 | 읽기만 |
| `registry.py` | 솔버 이름 → 함수 목록 | 읽기만 |

## 문제

| 이름 | 종류 | 특징 |
|---|---|---|
| `rosenbrock` | unconstrained | 좁고 휜 골짜기. 해에서 잔차 0 |
| `range_fit` | unconstrained | 앵커 4개 거리 측정 위치추정 (TDOA 축소판). 해에서도 잔차가 0이 아님 |
| `circle_fit` | constrained | 선형 최소제곱 해를 단위원 위로 제한 |
| `circle_rosenbrock` | constrained | Rosenbrock + 단위원. 국소 최소가 여러 개 |

## 단계

뒤 단계는 앞 단계 함수를 import 해서 다시 씁니다. **순서대로** 진행하세요.

| 단계 | 파일 | 구현할 함수 | 새로 연습하는 것 | 다시 쓰는 것 |
|---|---|---|---|---|
| 1 | `stage1_gauss_newton.py` | `solve` | 반복 루프, `@`, `np.linalg.solve`, history 복사 | |
| 2 | `stage2_gradient_descent.py` | `backtracking`, `solve` | 이중 루프, 함수 분리 | |
| 3 | `stage3_newton.py` | `make_positive_definite`, `solve` | 고유값, 다른 파일 함수 import | 2단계 `backtracking` |
| 4 | `stage4_levenberg_marquardt.py` | `solve` | 수락/거절 분기, 상태 변수 갱신 | |
| 5 | `stage5_sqp.py` | `solve_kkt`, `kkt_error`, `solve` | `np.block`, 슬라이싱, 승수 다루기 | |
| 6 | `stage6_sqp_merit.py` | `solve` | 지금까지의 조합 | 3단계, 5단계 함수 |
| 7 | `stage7_augmented_lagrangian.py` | `make_inner_problem`, `solve` | closure, 솔버를 부품으로 쓰기 | 3단계 `solve`, 5단계 `kkt_error` |

1단계는 빈칸 세 줄만 채우면 됩니다. 단계가 올라갈수록 미리 채워 둔 코드가 줄어듭니다.
각 파일 맨 위 docstring에 **목표 수식, 규칙(정지 조건, 반환 형식), 힌트**가 있습니다.

## 진행 방법

모든 명령은 저장소 루트(`8_TDOA/`)에서 실행합니다.

1. 단계 파일의 docstring 읽기
2. 함수 맨 위 `raise NotImplementedError(...)` 줄 지우기
3. 구현
4. 채점

   ```bash
   python -m unittest practice.test_practice.Stage1 -v
   ```

5. 결과 그리기

   ```bash
   python -m practice.plot --problem rosenbrock --solvers gauss_newton
   ```

전체 채점은 `python -m unittest practice.test_practice -v` 입니다. 아직 안 한 단계는 `skipped`로 나옵니다.

## 플롯

```bash
python -m practice.plot                                    # rosenbrock, 구현된 unconstrained 솔버 전부
python -m practice.plot --problem range_fit
python -m practice.plot --problem circle_fit               # constrained 솔버 전부
python -m practice.plot --problem rosenbrock --solvers gradient_descent newton
python -m practice.plot --problem circle_rosenbrock --x0 -1.2 1     # 시작점 바꾸기
python -m practice.plot --no-show                          # 창 없이 파일만 저장
```

- 왼쪽: 목적함수 등고선 위의 iterate 경로. constrained 문제는 h(x)=0 곡선을 점선으로 표시합니다.
- 오른쪽: 반복마다 최적성 지표가 줄어드는 모습 (세로축 log).
  - unconstrained: `||∇f||∞`
  - constrained: `max(||h||∞, ||∇f + Aᵀλ̂||∞)`
- 터미널에 솔버별 수렴 여부, 반복 수, 최종 x, f, 최적성이 표로 나옵니다.
- 그림은 `results/practice/<problem>.png`에 저장됩니다.
- 실행 중 에러가 나면 traceback 을 출력하고 그 솔버만 건너뜁니다.

## 공통 규칙

- 모든 `solve`는 `Result(x, history, converged)`를 반환합니다. constrained 솔버는 `lam=`도 넣습니다.
- `history`에는 `x0`부터 받아들인 iterate를 순서대로, **복사본으로** 담습니다.
- 수렴하지 못하면 예외를 던지지 말고 `converged=False`로 반환합니다.
- 입력 `x0`를 수정하지 않습니다.
- 라그랑지안 부호 규약: `L(x, λ) = f(x) + λᵀh(x)`.
- 역행렬(`np.linalg.inv`)로 선형 시스템을 풀지 않습니다. `np.linalg.solve`를 씁니다.

## 디버깅 팁

- 루프 안에 `print(k, x, np.linalg.norm(g, np.inf))`를 넣고 반복마다 값을 표로 보세요.
  수식에서 기대한 수렴 양상(선형, 초선형, 2차)과 비교하는 게 가장 빠른 디버깅입니다.
- shape 에러가 나면 `print(J.shape, r.shape)`부터 확인하세요. `problems.py` 맨 위에 각 값의 shape 표가 있습니다.
- 테스트 실패 메시지에 흔한 실수(복사 누락, 부호 규약 등)에 대한 힌트가 들어 있습니다.

## 다 한 뒤 관찰해 볼 것

정답이 정해진 질문은 아닙니다. 플롯과 print 로 직접 확인해 보세요.

1. **GN vs GD (rosenbrock):** GN은 2회, GD는 약 1만 회가 걸립니다. 골짜기 모양과 연결해서 설명해 보세요.
2. **GN vs Newton (range_fit):** 잔차가 0이 아닌 문제에서 두 방법의 마지막 몇 반복 수렴 속도를 비교해 보세요.
3. **SQP의 한계:** `--problem circle_fit --x0 -1.2 -0.5`에서 5단계 SQP와 6단계 merit SQP를 비교해 보세요.
4. **Penalty 계수:** 6단계 μ 갱신을 `max(μ, 2||λ⁺||∞)`(줄어들지 않게)로 바꾸면 같은 시작점에서 어떻게 될까요? α와 μ를 출력해 보세요.
5. **국소 최소:** `--problem circle_rosenbrock --x0 -1.2 1`은 어디로 수렴하나요?
6. **ALM 내부 솔버:** 7단계 `inner_solver`를 4단계 LM으로 바꾸면 `circle_fit`과 `circle_rosenbrock`에서 반복 수가 어떻게 달라지나요? 내부 문제의 잔차 크기와 연결해 보세요.
7. **허용오차와 부동소수점:** 7단계를 `tol=1e-8`로 돌리면 왜 느려질까요? f ≈ 2.4일 때 Armijo 비교가 구분할 수 있는 감소량의 크기를 생각해 보세요.

## 기존 프로젝트와의 관계

`optimization/` 폴더의 솔버는 같은 알고리즘을 TDOA 문제에 맞춰 방어 코드까지 넣어 구현한 버전입니다.
과제를 마친 뒤 비교해 보면 "핵심 알고리즘"과 "실전 코드에 필요한 것(입력 검증, 예외 처리, 옵션)"의 차이를 볼 수 있습니다.
