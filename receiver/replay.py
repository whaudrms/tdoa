"""저장된 프레임 CSV 로 오프라인 재생 (보드 없이 receiver 와 같은 신호처리/위치 추정을 다시 돌린다).

사용:
    python -m receiver.replay real_signal/labeled_capture/20261201_210935_20_15
    python -m receiver.replay <폴더> --solver linear_least_squares --low-hz 30000 --high-hz 50000
    python -m receiver.replay <폴더> --true-pos 0.2 0.15 --limit 100
    python -m receiver.replay <폴더> --gif results/labeled_capture/<폴더>.gif
    여러 폴더 x 모든 solver 의 GIF 는 receiver/replay_labeled.py

실제 위치(오차 계산용) 우선순위: --true-pos > 폴더 상위의 labels.csv > 없음.
labels.csv 에 한 폴더의 행이 여러 개면 목표 위치 여러 개로 보고 초록 별만 그린다 (오차 계산 안 함).
configs/receiver.yaml 의 true_position 은 다른 폴더에 잘못 붙을 수 있어 쓰지 않는다 (목표 위치 여러 개도).
--solver 를 주고 --ocp 를 주지 않으면 그 solver 에 맞는 OCP 를 고른다 (solver_ocp).
--gif 는 receiver 의 --plane 과 같은 센서 평면 그림을 프레임마다 그려 GIF 로 저장한다.
GIF 시간축은 처리 지연이 없다고 가정한 실시간이다: 보드가 프레임을 만드는 주기
(arduino.c FRAME_PERIOD_US = 200 ms, 5 Hz) 로 한 장씩 넘어가고, 빠진 frame_id 만큼은
직전 그림을 유지한다. 파일 저장 시각은 수신기 처리 지연/버퍼링이 섞여 있어 쓰지 않는다.
"""

import argparse
import csv
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from configs.loader import ConfigError, override
from ocp.constrained_least_square import SUPPORTED_SOLVERS as CONSTRAINED_SOLVERS
from ocp.registry import OCP_NAMES, get_ocp
from receiver.receiver import (Summary, add_processing_args, load_config, load_frame_csv,
                               position_plot, process_frame, select_channels,
                               update_position_plot)

# arduino.c 의 FRAME_PERIOD_US (200 ms). 보드가 프레임을 만드는 속도 = 실시간 재생 속도.
BOARD_FRAME_PERIOD_S = 0.2
BOARD_FPS = 1.0 / BOARD_FRAME_PERIOD_S

# 결과 파일 이름과 GIF 제목에 쓰는 solver 약어 (예: 20261201_210100_15_20_GN.gif)
SOLVER_TAGS = {'linear_least_squares': 'OLS',
               'gradient_descent': 'GD',
               'newton_method': 'NM',
               'gauss_newton': 'GN',
               'levenberg_marquardt': 'LM',
               'sqp': 'SQP',
               'active_set': 'AS',
               'barrier': 'BARRIER',
               'penalty': 'PENALTY',
               'augmented_lagrangian': 'ALM',
               'interior_point': 'IPM'}


def solver_tag(solver):
    return SOLVER_TAGS.get(solver, solver)


def solver_ocp(solver):
    """solver 와 짝이 맞는 OCP. 제약 solver 는 constrained_least_square 만, 비제약 solver 는
    error_least_square 만 받는다. linear_least_squares 는 OCP 를 쓰지 않는다."""
    return 'constrained_least_square' if solver in CONSTRAINED_SOLVERS else 'error_least_square'


def label_positions(folder):
    """폴더 상위의 labels.csv 에서 이 폴더의 위치들, (n, 2) [m]. 없으면 None.

    한 폴더에 행이 여러 개면 목표 위치 여러 개다 (예: 목표 5곳을 옮겨 가며 잰 캡처).
    """
    labels = Path(folder).parent / 'labels.csv'
    if not labels.exists():
        return None
    with open(labels, encoding='utf-8') as stream:
        points = [[float(row['true_x_m']), float(row['true_y_m'])]
                  for row in csv.DictReader(stream) if row['folder'] == Path(folder).name]
    return np.array(points) if points else None


def with_label(cfg, folder):
    """labels.csv 의 위치로 바꾼다 (receiver.yaml true_position 과 같은 규칙).

    한 개: 실제 위치 -> 오차 계산 + 초록 별. 여러 개: 목표 위치 -> 초록 별만, 오차 계산 안 함.
    라벨이 없으면 둘 다 None: yaml 의 값은 이 폴더와 무관할 수 있어 지운다
    (override 는 None 을 무시하므로 replace).
    """
    points = label_positions(folder)
    if points is not None and len(points) > 1:
        return replace(cfg, true_position=None, target_positions=points)
    return replace(cfg, true_position=None if points is None else points[0],
                   target_positions=None)


def replay(folder, cfg, gif=None, fps=BOARD_FPS, trail=30, limit=None):
    """folder 의 frame_*.csv 를 cfg 로 다시 처리해 Summary 를 돌려준다. gif 를 주면 GIF 도 저장.

    먼저 모든 프레임을 처리하고 (그림에 쓸 값만 남긴다) 그 다음 GIF 를 그린다.
    그래야 실제 위치를 모를 때도 추정 위치가 모두 보이도록 그림 범위를 정할 수 있다.
    """
    folder = Path(folder)
    frames = sorted(folder.glob('frame_*.csv'))
    if limit is not None:
        frames = frames[:limit]
    if not frames:
        raise FileNotFoundError(f'{folder} 에 frame_*.csv 가 없습니다')

    loc = cfg.localization
    print(f'재생: {folder}  ({len(frames)}프레임, {loc.propagation}, solver={loc.solver}, '
          f'ocp={loc.ocp}, {cfg.signal.filter_label})')

    summary = Summary()
    results = []  # (frame_id, 그림용 분석 결과, position)
    for path in frames:
        samples, pins = load_frame_csv(path)
        samples, slots = select_channels(samples, pins, cfg)
        frame_id = int(path.stem.split('_')[1])
        print(f'frame {frame_id:6d}')
        analysis, position = process_frame(samples, cfg, slots=slots)
        summary.add(analysis, position)
        # 파형 배열은 버리고 update_position_plot 이 쓰는 값만 남긴다 (프레임 수천 장 대비)
        lite = None if analysis is None else SimpleNamespace(
            tdoa_s=analysis.tdoa_s, reliable=analysis.reliable, min_snr=analysis.min_snr)
        results.append((frame_id, lite, position))

    if gif is not None:
        write_gif(results, cfg, gif, fps, trail)
    return summary


def estimate_extent(positions, sensors, reach_m=1.0, percentile=2.0):
    """그림 범위에 넣을 추정 위치 범위: (2, 2) [아래-왼쪽, 위-오른쪽] 또는 None.

    센서 중심에서 reach_m 안의 추정값만 보고 2~98 백분위를 쓴다. 발산한 추정값
    (수 km 밖) 이나 드문 튀는 값 때문에 그림이 터무니없이 커지지 않게 한다.
    """
    sensors = np.asarray(sensors, dtype=float)
    points = np.array([p for p in positions if p is not None], dtype=float).reshape(-1, 2)
    near = np.isfinite(points).all(axis=1)
    near[near] = np.linalg.norm(points[near] - sensors.mean(axis=0), axis=1) < reach_m
    if not near.any():
        return None
    return np.percentile(points[near], [percentile, 100 - percentile], axis=0)


GIF_DPI = 100
GIF_COLORS = 128


def make_palette(results, cfg, trail, extent, png, palette):
    """GIF 전체에 쓸 고정 팔레트를 palette 에 만든다.

    가운데쯤 프레임을 (이전 위치 꼬리까지) 따로 그려 그 색을 뽑는다. 프레임마다 팔레트를
    바꾸면 변하지 않은 배경도 매 프레임 다시 기록돼 파일이 약 3배 커진다.
    """
    import matplotlib
    plot = position_plot(cfg, trail, interactive=False, view_points=extent)
    try:
        middle = len(results) // 2
        for frame_id, analysis, position in results[max(middle - trail, 0):middle + 1]:
            update_position_plot(plot, cfg, analysis, position, f'frame {frame_id}')
        plot.fig.savefig(png, dpi=GIF_DPI)
    finally:
        plot.plt.close(plot.fig)
    subprocess.run([matplotlib.rcParams['animation.ffmpeg_path'], '-loglevel', 'error', '-y',
                    '-i', str(png), '-vf', f'palettegen=max_colors={GIF_COLORS}', str(palette)],
                   check=True)


def gif_writer(fps, palette=None):
    """palette 가 있으면 ffmpeg 으로 프레임을 바로 흘려보낸다: 프레임 수와 상관없이 메모리가
    일정하다 (수천 장 캡처용). 없으면 PillowWriter: 모든 프레임을 메모리에 모아 긴 캡처에는 맞지 않다.
    """
    from matplotlib import animation
    if palette is None:
        return animation.PillowWriter(fps=fps)
    return animation.FFMpegWriter(fps=fps, extra_args=[
        '-i', str(palette), '-filter_complex', '[0:v][1:v]paletteuse=dither=none',
        '-loop', '0'])


def write_gif(results, cfg, gif, fps=BOARD_FPS, trail=30):
    """replay 결과를 receiver --plane 과 같은 그림으로 프레임마다 그려 GIF 로 저장한다."""
    import matplotlib
    matplotlib.use('Agg')  # 창 없이 파일로만 저장
    from matplotlib.animation import FFMpegWriter
    gif = Path(gif)
    gif.parent.mkdir(parents=True, exist_ok=True)
    extent = estimate_extent([p for _, _, p in results], cfg.ordered_sensors)
    tag = solver_tag(cfg.localization.solver)
    with tempfile.TemporaryDirectory() as tmp:
        palette = None
        if FFMpegWriter.isAvailable():
            palette = Path(tmp) / 'palette.png'
            make_palette(results, cfg, trail, extent, Path(tmp) / 'sample.png', palette)
        plot = position_plot(cfg, trail, interactive=False, view_points=extent)
        writer = gif_writer(fps, palette)
        try:
            with writer.saving(plot.fig, str(gif), dpi=GIF_DPI):
                last_id = None
                for frame_id, analysis, position in results:
                    # 빠진 frame_id 동안은 직전 그림을 유지해 보드 시간축을 지킨다
                    if last_id is not None:
                        for _ in range(max(frame_id - last_id - 1, 0)):
                            writer.grab_frame()
                    update_position_plot(plot, cfg, analysis, position,
                                         f'{tag}  frame {frame_id}')
                    writer.grab_frame()
                    last_id = frame_id
        finally:
            plot.plt.close(plot.fig)
    print(f'GIF 저장: {gif}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='frame_*.csv 가 있는 캡처 폴더')
    parser.add_argument('--limit', type=int, help='앞에서부터 이 프레임 수만 재생')
    parser.add_argument('--ocp', choices=OCP_NAMES,
                        help='목적함수 (기본: --solver 를 주면 그 solver 에 맞는 것, 아니면 config)')
    parser.add_argument('--gif', type=Path, help='센서 평면 그림을 프레임마다 담은 GIF 저장 경로')
    parser.add_argument('--fps', type=float, default=BOARD_FPS,
                        help=f'GIF 초당 프레임 수 (기본: {BOARD_FPS:g}, 보드 프레임 주기와 같아 실시간)')
    parser.add_argument('--trail', type=int, default=30,
                        help='GIF 에 함께 표시할 이전 위치 개수 (기본: 30)')
    add_processing_args(parser)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit 은 1 이상이어야 합니다')
    if args.fps <= 0:
        parser.error('--fps 는 0 보다 커야 합니다')
    if args.trail < 0:
        parser.error('--trail 은 0 이상이어야 합니다')

    folder = args.folder.resolve()
    cfg = load_config(args, parser)
    ocp = args.ocp or (solver_ocp(args.solver) if args.solver else None)
    if ocp is not None:
        if cfg.localization.solver != 'linear_least_squares':
            try:
                get_ocp(ocp, cfg.localization.solver)
            except ValueError as exc:
                parser.error(str(exc))
        cfg = override(cfg, localization=override(cfg.localization, ocp=ocp))
    if args.true_pos is None:
        cfg = with_label(cfg, folder)

    try:
        summary = replay(folder, cfg, args.gif and args.gif.resolve(), args.fps, args.trail,
                         args.limit)
    except (ConfigError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
    summary.print(cfg)


if __name__ == '__main__':
    main()
