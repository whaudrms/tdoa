"""실측 캡처 프레임 하나의 error_least_square 목적함수를 3D 곡면 + 등고선으로 그린다.

plot_error_least_square.py 와 같은 형식에, Newton method 가 왜 발산하는지 보이도록
- 왼쪽 3D: 같은 초기값에서 출발한 newton_method 와 gauss_newton 의 반복 경로와 실제 위치.
  기본 시점 (elev 35, azim -120) 은 Newton 이 내려가는 쪽 (센서 아래) 이 앞에 오도록 골랐다.
  창 밖 반복점은 그리지 않고 범례에 최종 거리를 적는다.
- 오른쪽 등고선: 지형, 센서, 실제 위치, 초기값, 같은 두 반복 경로 (창 밖으로 나가는 선은 축에서 잘림),
  정확한 헤시안이 양의 정부호가 아닌 영역 (Newton 방향이 하강을 보장하지 않는 곳) 을 빗금으로,
  그 경계를 점선으로 그린다. 판정은 실베스터 판정법: H 가 양의 정부호 ⇔ H11 > 0 그리고 det H > 0.

사용 (프로젝트 루트에서):
    python3 -m visualization.plot_capture_objective real_signal/labeled_capture/20261201_210100_15_20
    python3 -m visualization.plot_capture_objective <폴더> --frame 10222
--frame 을 안 주면 newton_method 가 발산한 (센서 중심에서 1 m 이상) 첫 프레임을 고른다.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from configs.loader import load_receiver_config  # noqa: E402
from ocp.error_least_square import objective, objective_gradient_hessian  # noqa: E402
from ocp.registry import solver_options  # noqa: E402
from optimization.solvers import SOLVERS  # noqa: E402
from receiver.receiver import ROOT, analyze_frame, load_frame_csv, select_channels  # noqa: E402
from receiver.replay import with_label  # noqa: E402

DIVERGED_M = 1.0  # receiver/compare_labeled.py 와 같은 발산 기준
PATHS = (('newton_method', 'orangered'), ('gauss_newton', 'magenta'))


def frame_tdoa(path, cfg):
    """receiver 와 같은 신호처리로 거리 환산 TDOA [s] 를 구한다. 신뢰할 수 없으면 None."""
    signal, loc = cfg.signal, cfg.localization
    samples, pins = load_frame_csv(path)
    samples, slots = select_channels(samples, pins, cfg)
    try:
        analysis = analyze_frame(samples, signal.low_hz, signal.high_hz, signal.search_range_ms,
                                 min_snr=signal.min_snr, reference=cfg.reference, slots=slots,
                                 **signal.filter_options)
    except ValueError:
        return None
    return loc.range_tdoa(analysis.tdoa_s) if analysis.reliable else None


def solve(name, sensors, tdoa, loc):
    options = solver_options(name, 'error_least_square', loc.lm_lambda)
    return SOLVERS[name](sensors, tdoa, loc.sound_speed, return_history=True, **options)


def inside(points, xlim, ylim):
    return ((points[:, 0] >= xlim[0]) & (points[:, 0] <= xlim[1])
            & (points[:, 1] >= ylim[0]) & (points[:, 1] <= ylim[1]))


def plot_frame(sensors, delta_r, true_position, histories, xlim, ylim, points, title,
               elev=35, azim=-120):
    """왼쪽 3D: 곡면 + 반복 경로. 오른쪽: 등고선 + 헤시안 정부호 (행렬식 판정) + 반복 경로."""
    x, y = np.meshgrid(np.linspace(*xlim, points), np.linspace(*ylim, points))
    grid = np.column_stack((x.ravel(), y.ravel()))
    values = np.array([objective(p, sensors, delta_r) for p in grid]).reshape(x.shape)
    hessians = np.array([objective_gradient_hessian(p, sensors, delta_r)[2] for p in grid])
    # 실베스터 판정법 (2x2): 양의 정부호 ⇔ D1 = H11 > 0 그리고 D2 = det H > 0
    det = (hessians[:, 0, 0] * hessians[:, 1, 1] - hessians[:, 0, 1] * hessians[:, 1, 0]).reshape(x.shape)
    h11 = hessians[:, 0, 0].reshape(x.shape)
    not_pd = ~((h11 > 0) & (det > 0))
    # 경계용 연속 함수: PD 에서만 양수, 나머지 (부정치, 음의 정부호) 는 음수.
    # 음의 정부호 영역만 부호를 뒤집으므로 연속이고, 0 등고선이 정확히 PD 경계 (det H = 0, H11 > 0) 가 된다
    pd_margin = np.where(h11 > 0, det, -np.abs(det))
    height = lambda p: objective(p, sensors, delta_r)  # noqa: E731

    # 범례를 각 그림 아래에 두려고 여백을 직접 잡는다 (matplotlib 3.5 constrained 는 축 밖 범례를 못 다룬다)
    fig = plt.figure(figsize=(13, 6.4))
    fig.subplots_adjust(left=0.02, right=0.95, top=0.95, bottom=0.2, wspace=0.08)
    # computed_zorder=False: 곡면 뒤에 있어도 경로가 가려지지 않게 zorder 순서로 그린다
    surface = fig.add_subplot(121, projection='3d', computed_zorder=False)
    contour = fig.add_subplot(122)

    # ---- 왼쪽 3D
    artist = surface.plot_surface(x, y, values, cmap='viridis', rcount=points, ccount=points,
                                  alpha=1.0, zorder=1)
    surface.set(xlabel='x [m]', ylabel='y [m]', zlabel='F(x, y) [m²]', title=title)
    surface.view_init(elev=elev, azim=azim)
    surface.scatter(*true_position, height(true_position), marker='X', s=90, color='lime',
                    edgecolors='black', label='True position', zorder=6)
    shown_counts = {}
    for name, color in PATHS:
        history = histories[name]
        mask = inside(history, xlim, ylim)
        shown = len(history) if mask.all() else int(np.argmin(mask))  # 처음 창을 벗어나기 전까지
        shown_counts[name] = shown
        label = f'{name} ({len(history) - 1} it'
        if shown < len(history):  # 창 밖으로 나간 경로: 마지막 점까지의 거리를 범례에 적는다
            away = np.linalg.norm(history[-1] - sensors.mean(axis=0))
            label += f', leaves plot → {away / 1e3:,.0f} km' if away >= 1e3 else \
                f', leaves plot → {away:.1f} m'
        surface.plot(history[:shown, 0], history[:shown, 1], [height(p) for p in history[:shown]],
                     'o-', color=color, markersize=3, label=label + ')', zorder=7)
    start = histories['newton_method'][0]
    surface.scatter(*start, height(start), marker='s', color='cyan', edgecolors='black', s=50,
                    label='Initial state', zorder=9)

    # ---- 오른쪽 등고선: 지형, 헤시안 정부호 (행렬식 판정), 반복 경로
    contour.contourf(x, y, values, levels=40, cmap='viridis')
    # 양의 정부호가 아니면 Newton 의 이차 모델에 최솟점이 없다 (부정치·음의 정부호 구분 없이)
    with plt.rc_context({'hatch.color': (1, 1, 1, 0.45), 'hatch.linewidth': 0.5}):
        contour.contourf(x, y, not_pd.astype(float), levels=[0.5, 1.5], colors='none',
                         hatches=['//'])
    contour.contour(x, y, pd_margin, levels=[0], colors='white', linewidths=1.2, linestyles='--')
    contour.scatter(sensors[:, 0], sensors[:, 1], marker='^',
                    color='white', edgecolors='black', label='Sensors', zorder=5)
    contour.scatter(*sensors[0], marker='*', s=150, color='orange',
                    edgecolors='black', label='Reference sensor', zorder=5)
    contour.scatter(*true_position, marker='X', s=90, color='lime', edgecolors='black',
                    label='True position', zorder=6)
    for name, color in PATHS:
        # 창 밖 첫 점까지 이어 그려 축에서 잘리게 한다 (어느 쪽으로 튀었는지 보인다).
        # 반복 횟수와 최종 거리는 3D 범례에 있으니 여기 범례는 이름만 둔다
        history = histories[name][:shown_counts[name] + 1]
        contour.plot(history[:, 0], history[:, 1], 'o-', color=color, markersize=3, label=name,
                     zorder=7)
    contour.scatter(*start, marker='s', color='cyan', edgecolors='black', s=50,
                    label='Initial state', zorder=8)
    contour.set(xlabel='x [m]', ylabel='y [m]', title='Objective contours',
                xlim=xlim, ylim=ylim, aspect='equal')
    handles, _ = contour.get_legend_handles_labels()
    handles += [Patch(facecolor='0.75', edgecolor='white', hatch='//',
                      label='Not positive definite (H₁₁ ≤ 0 or det H ≤ 0)')]
    handles += [Line2D([], [], color='0.3', linestyle='--', label='Positive-definite boundary')]
    fig.colorbar(artist, ax=[surface, contour], shrink=0.8, pad=0.02, label='F(x, y) [m²]')
    # 범례는 colorbar 가 축 자리를 정한 뒤, 각 그림 가운데 아래 같은 높이에 둔다
    for axis, kwargs in ((surface, {}), (contour, {'handles': handles})):
        box = axis.get_position()
        axis.legend(loc='upper center', bbox_to_anchor=((box.x0 + box.x1) / 2, 0.135),
                    bbox_transform=fig.transFigure, ncol=2, fontsize=8.5, framealpha=0.95,
                    **kwargs)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='라벨 캡처 폴더 (실제 위치 하나)')
    parser.add_argument('--frame', type=int, help='frame id (기본: newton_method 가 발산한 첫 프레임)')
    parser.add_argument('--xlim', nargs=2, type=float, default=(-0.1, 0.4))
    parser.add_argument('--ylim', nargs=2, type=float, default=(-0.25, 0.35))
    parser.add_argument('--points', type=int, default=151)
    parser.add_argument('--elev', type=float, default=35, help='3D 시점 고도각 [deg]')
    parser.add_argument('--azim', type=float, default=-120, help='3D 시점 방위각 [deg] (기본: 안장점이 앞에 보이는 쪽)')
    parser.add_argument('--save', type=Path, help='기본: results/labeled_capture/<폴더>/'
                                                  'objective_3d/frame_<id>.png')
    args = parser.parse_args()
    folder = args.folder.resolve()
    cfg = with_label(load_receiver_config(), folder)
    if cfg.true_position is None:
        parser.error('실제 위치가 하나인 라벨 폴더만 그릴 수 있습니다')
    sensors = np.asarray(cfg.ordered_sensors, dtype=float)
    loc = cfg.localization
    center = sensors.mean(axis=0)

    frames = sorted(folder.glob('frame_*.csv'))
    if args.frame is not None:
        frames = [folder / f'frame_{args.frame:06d}.csv']
    chosen = None
    for path in frames:
        tdoa = frame_tdoa(path, cfg)
        if tdoa is None:
            continue
        histories = {name: solve(name, sensors, tdoa, loc)[2] for name, _ in PATHS}
        if args.frame is not None or np.linalg.norm(
                histories['newton_method'][-1] - center) >= DIVERGED_M:
            chosen = path, tdoa, histories
            break
    if chosen is None:
        parser.error('그릴 프레임이 없습니다 (신뢰 프레임이 아니거나 newton_method 발산 프레임 없음)')
    path, tdoa, histories = chosen
    frame_id = int(path.stem.split('_')[1])
    delta_r = loc.sound_speed * np.asarray(tdoa)
    title = f'error_least_square objective (frame {frame_id})'
    fig = plot_frame(sensors, delta_r, np.asarray(cfg.true_position), histories,
                     args.xlim, args.ylim, args.points, title, args.elev, args.azim)
    save = args.save or (ROOT / 'results' / 'labeled_capture' / folder.name / 'objective_3d'
                         / f'frame_{frame_id:06d}.png')
    save.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save, dpi=180)
    plt.close(fig)
    print(f'Saved: {save}')
    for name, _ in PATHS:
        print(f'{name}: {len(histories[name]) - 1} it, final {histories[name][-1]}')


if __name__ == '__main__':
    main()
