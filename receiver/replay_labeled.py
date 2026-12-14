"""라벨 폴더마다 모든 solver 로 오프라인 재생해 GIF 와 오차 요약을 만든다.

사용:
    python -m receiver.replay_labeled                              # 모든 폴더 x 모든 solver
    python -m receiver.replay_labeled --solvers gauss_newton sqp   # 일부 solver 만 다시
    python -m receiver.replay_labeled --jobs 4 --limit 20
    python -m receiver.replay_labeled --folders real_signal/due_capture/20261201_211002 \\
        --out results/unlabeled_capture                            # 실제 위치 모르는 캡처

결과 (기본 results/labeled_capture):
    <폴더>/<폴더>_<약어>.gif   예: 20261201_210100_15_20/20261201_210100_15_20_GN.gif
    summary.csv                폴더 x solver 별 위치 오차 (labels.csv 의 실제 위치 기준)
약어는 receiver.replay.SOLVER_TAGS, OCP 는 solver 에 맞춰 고른다 (receiver.replay.solver_ocp).
GIF 는 보드 프레임 주기(200 ms) 그대로의 실시간 속도다.
"""

import argparse
import contextlib
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # 작업 프로세스에서 창을 열지 않는다

import numpy as np  # noqa: E402

from configs.loader import (RECEIVER_CONFIG, check_solver_sensors,  # noqa: E402
                            load_receiver_config, override)
from optimization.solvers import SOLVERS  # noqa: E402
from receiver.receiver import ROOT  # noqa: E402
from receiver.replay import (BOARD_FPS, replay, solver_ocp, solver_tag,  # noqa: E402
                             with_label)

LABELED_ROOT = ROOT / 'real_signal' / 'labeled_capture'
OUT_ROOT = ROOT / 'results' / 'labeled_capture'
# diverged: 센서 중심에서 DIVERGED_M 보다 먼 추정 수.
# jitter_median_mm: 이어지는 두 추정 위치 사이 거리의 중앙값 (발산값 제외). 음원이 천천히 움직이면
#   작을수록 안정적이라, 실제 위치를 모르는 캡처에서도 solver 를 비교할 수 있다.
COLUMNS = ['folder', 'solver', 'tag', 'ocp', 'true_x_m', 'true_y_m', 'frames', 'reliable',
           'localized', 'diverged', 'median_x_m', 'median_y_m', 'jitter_median_mm',
           'median_error_mm', 'rms_error_mm', 'max_error_mm', 'median_position_error_mm', 'gif']
DIVERGED_M = 1.0


def _fmt(value, spec):
    return '' if value is None else format(value, spec)


def run(folder, solver, out_root, config, fps, trail, limit):
    """폴더 하나를 solver 하나로 재생해 GIF 를 만들고 summary.csv 한 줄을 돌려준다."""
    cfg = load_receiver_config(config)
    localization = override(cfg.localization, solver=solver, ocp=solver_ocp(solver))
    check_solver_sensors(localization, len(cfg.sensors), cfg.path)
    cfg = with_label(override(cfg, localization=localization), folder)
    gif = out_root / folder.name / f'{folder.name}_{solver_tag(solver)}.gif'
    with contextlib.redirect_stdout(io.StringIO()):  # 프레임마다 출력은 버린다
        summary = replay(folder, cfg, gif, fps, trail, limit)

    truth = cfg.true_position
    positions = np.asarray(summary.positions, dtype=float).reshape(-1, 2)
    median = np.median(positions, axis=0) if len(positions) else None
    errors = (np.linalg.norm(positions - truth, axis=1) * 1e3
              if truth is not None and len(positions) else None)
    center = np.asarray(cfg.ordered_sensors, dtype=float).mean(axis=0)
    near = positions[np.linalg.norm(positions - center, axis=1) < DIVERGED_M]
    jitter = (np.median(np.linalg.norm(np.diff(near, axis=0), axis=1)) * 1e3
              if len(near) > 1 else None)
    return {
        'folder': folder.name, 'solver': solver, 'tag': solver_tag(solver),
        'ocp': '' if solver == 'linear_least_squares' else localization.ocp,
        'true_x_m': _fmt(None if truth is None else truth[0], '.3f'),
        'true_y_m': _fmt(None if truth is None else truth[1], '.3f'),
        'frames': summary.total, 'reliable': len(summary.tdoas), 'localized': len(positions),
        'diverged': len(positions) - len(near),
        'median_x_m': _fmt(None if median is None else median[0], '.6f'),
        'median_y_m': _fmt(None if median is None else median[1], '.6f'),
        'jitter_median_mm': _fmt(jitter, '.2f'),
        'median_error_mm': _fmt(None if errors is None else np.median(errors), '.2f'),
        'rms_error_mm': _fmt(None if errors is None else np.sqrt(np.mean(errors ** 2)), '.4g'),
        'max_error_mm': _fmt(None if errors is None else errors.max(), '.4g'),
        'median_position_error_mm': _fmt(
            None if errors is None else np.linalg.norm(median - truth) * 1e3, '.2f'),
        'gif': gif.relative_to(out_root).as_posix(),
    }


def write_summary(path, rows):
    """이번에 돌린 (folder, solver) 행으로 기존 summary.csv 의 같은 행을 바꾼다."""
    merged = {}
    if path.exists():
        with open(path, encoding='utf-8') as stream:
            merged = {(r['folder'], r['solver']): r for r in csv.DictReader(stream)}
    merged.update({(r['folder'], r['solver']): r for r in rows})
    order = list(SOLVERS)
    keys = sorted(merged, key=lambda k: (k[0], order.index(k[1]) if k[1] in order else len(order)))
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(merged[k] for k in keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=LABELED_ROOT,
                        help=f'라벨 캡처 폴더들의 상위 폴더 (기본: {LABELED_ROOT.relative_to(ROOT)})')
    parser.add_argument('--folders', type=Path, nargs='+',
                        help='--root 를 훑는 대신 이 캡처 폴더들만. 상위 폴더에 labels.csv 가 '
                             '없으면 실제 위치 없이 (오차 없이) 그린다')
    parser.add_argument('--out', type=Path, default=OUT_ROOT,
                        help=f'결과 폴더 (기본: {OUT_ROOT.relative_to(ROOT)})')
    parser.add_argument('--config', type=Path, default=RECEIVER_CONFIG,
                        help=f'설정 파일 (기본: {RECEIVER_CONFIG.relative_to(ROOT)})')
    parser.add_argument('--solvers', nargs='+', choices=tuple(SOLVERS), default=list(SOLVERS),
                        help='돌릴 solver (기본: 전부)')
    parser.add_argument('--jobs', type=int, default=os.cpu_count(), help='동시에 돌릴 작업 수')
    parser.add_argument('--fps', type=float, default=BOARD_FPS,
                        help=f'GIF 초당 프레임 수 (기본: {BOARD_FPS:g}, 실시간)')
    parser.add_argument('--trail', type=int, default=30, help='이전 위치 표시 개수 (기본: 30)')
    parser.add_argument('--limit', type=int, help='폴더마다 앞에서부터 이 프레임 수만')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs 는 1 이상이어야 합니다')

    out_root = args.out.resolve()
    if args.folders:
        folders = sorted({p.resolve() for p in args.folders})
        empty = [str(p) for p in folders if not any(p.glob('frame_*.csv'))]
        if empty:
            parser.error(f'frame_*.csv 가 없는 폴더: {", ".join(empty)}')
    else:
        root = args.root.resolve()
        folders = sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob('frame_*.csv')))
        if not folders:
            parser.error(f'{root} 아래에 frame_*.csv 가 있는 폴더가 없습니다')
    # 오래 걸리는 interior_point 를 먼저 넣어 마지막에 혼자 남지 않게 한다
    tasks = sorted(((f, s) for f in folders for s in args.solvers),
                   key=lambda task: task[1] != 'interior_point')
    print(f'{len(folders)}개 폴더 x {len(args.solvers)}개 solver = {len(tasks)}개 GIF -> {out_root}')

    rows, failed = [], []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
        futures = {pool.submit(run, folder, solver, out_root, args.config, args.fps, args.trail,
                               args.limit): (folder, solver) for folder, solver in tasks}
        for done, future in enumerate(as_completed(futures), start=1):
            folder, solver = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # 한 작업이 실패해도 나머지는 계속
                failed.append((folder.name, solver))
                print(f'[{done:3d}/{len(tasks)}] {folder.name}  {solver_tag(solver):8s} 실패: {exc}')
                continue
            rows.append(row)
            error = row['median_error_mm'] or '-'
            print(f'[{done:3d}/{len(tasks)}] {folder.name}  {row["tag"]:8s} '
                  f'위치 {row["localized"]}/{row["frames"]}  중앙값 오차 {error} mm')

    write_summary(out_root / 'summary.csv', rows)
    print(f'요약: {out_root / "summary.csv"}')
    if failed:
        print(f'실패 {len(failed)}개: ' + ', '.join(f'{f} {solver_tag(s)}' for f, s in failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
