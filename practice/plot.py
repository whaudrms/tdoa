"""솔버 실행 결과를 그립니다.  (제공 코드)

왼쪽:  목적함수 등고선 위의 iterate 경로 (constrained 문제는 h(x)=0 곡선도 표시)
오른쪽: 반복마다 최적성 지표(problem.optimality)가 줄어드는 모습

사용 예
-------
python -m practice.plot                                   # rosenbrock + unconstrained 솔버 전부
python -m practice.plot --problem range_fit
python -m practice.plot --problem circle_fit              # constrained 솔버 전부
python -m practice.plot --problem rosenbrock --solvers gauss_newton newton
python -m practice.plot --problem circle_rosenbrock --x0 -1.2 1
python -m practice.plot --no-show                         # 창 없이 파일만 저장

아직 구현하지 않은 솔버는 건너뛰고, 실행 중 에러가 난 솔버는 traceback 을 출력합니다.
"""

import argparse
import os
import sys
import traceback

import numpy as np

from practice.problems import PROBLEMS, get_problem
from practice.registry import SOLVERS, solvers_for

# 솔버마다 고정된 색과 마커 (선택한 솔버 개수와 관계없이 같은 솔버는 같은 색)
SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']
SERIES_MARKERS = ['o', 's', '^', 'D']
TEXT_SECONDARY = '#666666'
CONTOUR_COLOR = '#b5b5b5'


def run_solvers(problem, names, x0):
    results = {}
    for name in names:
        stage, _, solve = SOLVERS[name]
        try:
            result = solve(problem, x0)
        except NotImplementedError as exc:
            print(f'[건너뜀] {name:22s} ({stage}단계 미구현: {exc})')
            continue
        except Exception:
            print(f'[에러]   {name:22s} 실행 중 예외가 발생했습니다:')
            traceback.print_exc()
            continue
        results[name] = result
    return results


def print_table(problem, results):
    if not results:
        return
    print()
    print(f'{"solver":22s} {"converged":>9s} {"iters":>6s} {"x1":>11s} {"x2":>11s} '
          f'{"f(x)":>11s} {"optimality":>11s}')
    for name, res in results.items():
        x = np.asarray(res.x, dtype=float)
        print(f'{name:22s} {str(res.converged):>9s} {res.iterations:6d} {x[0]:11.6f} {x[1]:11.6f} '
              f'{problem.objective(x):11.4e} {problem.optimality(x):11.2e}')
    print()


def objective_grid(problem, n=200):
    xs = np.linspace(*problem.xlim, n)
    ys = np.linspace(*problem.ylim, n)
    X, Y = np.meshgrid(xs, ys)
    F = np.array([[problem.objective((x, y)) for x in xs] for y in ys])
    H = None
    if problem.constrained:
        H = np.array([[problem.constraint((x, y))[0] for x in xs] for y in ys])
    return X, Y, F, H


def plot(problem, results, x0, color_of, out_path, show):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax_path, ax_conv) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # ---- 왼쪽: 등고선 + 경로 -----------------------------------------------
    X, Y, F, H = objective_grid(problem)
    logF = np.log10(F + 1e-12)
    levels = np.unique(np.quantile(logF, np.linspace(0.01, 0.99, 22)))
    ax_path.contour(X, Y, logF, levels=levels, colors=CONTOUR_COLOR, linewidths=0.7,
                    linestyles='solid')
    if H is not None:
        ax_path.contour(X, Y, H, levels=[0.0], colors='#191919', linewidths=1.4, linestyles='--')
        ax_path.plot([], [], color='#191919', linestyle='--', linewidth=1.4, label='h(x) = 0')

    ax_path.plot(*x0, marker='o', markersize=9, markerfacecolor='white',
                 markeredgecolor='#191919', markeredgewidth=1.5, linestyle='none', label='x0', zorder=5)

    for name, res in results.items():
        color, marker = color_of[name]
        path = np.array(res.history, dtype=float)
        show_markers = len(path) <= 80
        ax_path.plot(path[:, 0], path[:, 1], color=color, linewidth=1.6,
                     marker=marker if show_markers else None, markersize=4,
                     label=f'{name} ({res.iterations} it)', zorder=3)
        ax_path.plot(path[-1, 0], path[-1, 1], marker=marker, markersize=10, color=color,
                     markeredgecolor='white', markeredgewidth=1.5, linestyle='none', zorder=6)

    ax_path.set_xlim(problem.xlim)
    ax_path.set_ylim(problem.ylim)
    ax_path.set_aspect('equal', adjustable='box')
    ax_path.set_xlabel('x1')
    ax_path.set_ylabel('x2')
    ax_path.set_title(f'{problem.description}\ncontours of log10 f(x)', fontsize=11)
    ax_path.legend(loc='best', fontsize=8, framealpha=0.9)

    # ---- 오른쪽: 수렴 그래프 -------------------------------------------------
    for name, res in results.items():
        color, marker = color_of[name]
        values = np.array([max(problem.optimality(x), 1e-17) for x in res.history])
        iters = np.arange(len(values))
        ax_conv.plot(iters, values, color=color, linewidth=1.6,
                     marker=marker if len(values) <= 80 else None, markersize=4, label=name)

    ax_conv.set_yscale('log')
    ax_conv.set_xscale('symlog', linthresh=10)
    ax_conv.set_xlim(left=0)
    ax_conv.set_xlabel('iteration  (linear up to 10, log after)')
    metric = 'max(|h|, |grad L|)' if problem.constrained else '|grad f|'
    ax_conv.set_ylabel(f'optimality  {metric}  (inf-norm)')
    ax_conv.set_title('convergence', fontsize=11)
    ax_conv.grid(True, which='major', color='#e6e6e6', linewidth=0.8)
    if results:
        ax_conv.legend(loc='best', fontsize=8, framealpha=0.9)

    for ax in (ax_path, ax_conv):
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    print(f'그림 저장: {out_path}')
    if show:
        plt.show()


def main(argv=None):
    parser = argparse.ArgumentParser(description='practice 솔버 실행 결과 플롯')
    parser.add_argument('--problem', default='rosenbrock', choices=list(PROBLEMS))
    parser.add_argument('--solvers', nargs='+', choices=list(SOLVERS),
                        help='그릴 솔버 (생략하면 문제 종류에 맞는 솔버 전부)')
    parser.add_argument('--x0', nargs=2, type=float, metavar=('X1', 'X2'),
                        help='시작점 (생략하면 문제의 기본 시작점)')
    parser.add_argument('--out', help='저장 경로 (기본: results/practice/<problem>.png)')
    parser.add_argument('--no-show', action='store_true', help='창을 띄우지 않고 파일만 저장')
    args = parser.parse_args(argv)

    problem = get_problem(args.problem)
    available = solvers_for(problem)
    names = args.solvers or available
    wrong = [n for n in names if n not in available]
    if wrong:
        kind = 'constrained' if problem.constrained else 'unconstrained'
        parser.error(f'{args.problem} 는 {kind} 문제입니다. 쓸 수 있는 솔버: {", ".join(available)}')

    x0 = problem.x0 if args.x0 is None else np.array(args.x0, dtype=float)
    color_of = {name: (SERIES_COLORS[i], SERIES_MARKERS[i]) for i, name in enumerate(available)}

    print(f'문제: {problem.name}   시작점: {x0}')
    results = run_solvers(problem, names, x0)
    print_table(problem, results)
    if not results:
        print('실행된 솔버가 없습니다. 먼저 솔버를 구현하세요. (README.md 참고)')
        return 1
    out_path = args.out or os.path.join('results', 'practice', f'{problem.name}.png')
    plot(problem, results, x0, color_of, out_path, show=not args.no_show)
    return 0


if __name__ == '__main__':
    sys.exit(main())
