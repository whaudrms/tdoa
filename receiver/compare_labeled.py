"""라벨 캡처 폴더마다 baseline / gradient descent / newton method / gauss newton 을
results/run (run.py) 과 같은 형식의 막대그래프로 비교한다. 신호처리는 receiver 와 같다.

사용:
    python -m receiver.compare_labeled                     # 실제 위치가 하나인 라벨 폴더 전부
    python -m receiver.compare_labeled --folders real_signal/labeled_capture/20261201_210935_20_15

결과 (기본 results/labeled_capture):
    <폴더>/solver_comparison/
        position_rmse.png/.csv  프레임별 위치 오차의 RMSE. 센서 중심에서 1 m 넘게 벗어난
                                발산 추정은 빼고 계산하고, '발산/푼 프레임' 을 막대 위 빨간 글씨로 적는다
        solver_time.png/.csv    한 번 호출 시간 (초기화 포함) 중앙값 + 25~75% 구간.
                                프레임마다 warmup 뒤 solver 순서를 섞어 repeats 번씩 잰다 (run.py 방식)
        iterations.png/.csv     프레임당 바깥 반복 횟수의 평균 (direct solve: 0)
    solver_comparison/          모든 폴더를 합친 같은 세 그래프.
                                RMSE 는 폴더별 RMSE 의 평균, 시간과 반복 횟수는 모든 프레임을 모아서
목표 위치가 여러 개인 폴더 (예: five_target) 는 오차를 정할 수 없어 건너뛴다.
"""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402

from configs.loader import load_receiver_config  # noqa: E402
from ocp.registry import solver_options  # noqa: E402
from optimization.solvers import SOLVERS  # noqa: E402
from receiver.receiver import (ROOT, analyze_frame, load_frame_csv,  # noqa: E402
                               select_channels)
from receiver.replay import solver_ocp, with_label  # noqa: E402

COMPARED = ('linear_least_squares', 'gradient_descent', 'newton_method', 'gauss_newton')
LABELED_ROOT = ROOT / 'real_signal' / 'labeled_capture'
OUT_ROOT = ROOT / 'results' / 'labeled_capture'
SUBDIR = 'solver_comparison'
DIVERGED_M = 1.0  # receiver/replay_labeled.py 의 발산 기준과 같다
# run.py plot_comparison 과 같은 색 (ColorBrewer)
COLORS = ['#377eb8', '#e41a1c', '#4daf4a', '#ff7f00', '#984ea3', '#a65628']


def ocp_label(name):
    return 'linear_least_square' if name == 'linear_least_squares' else solver_ocp(name)


def evaluate_folder(folder, cfg, warmup, repeats, seed):
    """폴더의 신뢰 프레임마다 네 solver 를 풀어 오차/반복 횟수/호출 시간을 모은다."""
    signal, loc = cfg.signal, cfg.localization
    sensors = cfg.ordered_sensors
    center = np.asarray(sensors, dtype=float).mean(axis=0)
    options = {name: solver_options(name, solver_ocp(name), loc.lm_lambda) for name in COMPARED}
    rng = np.random.default_rng(seed)
    data = {name: dict(errors=[], diverged=0, failed=0, iterations=[], times=[])
            for name in COMPARED}
    frames = sorted(Path(folder).glob('frame_*.csv'))
    reliable = 0
    for path in frames:
        samples, pins = load_frame_csv(path)
        samples, slots = select_channels(samples, pins, cfg)
        try:
            analysis = analyze_frame(samples, signal.low_hz, signal.high_hz,
                                     signal.search_range_ms, min_snr=signal.min_snr,
                                     reference=cfg.reference, slots=slots,
                                     **signal.filter_options)
        except ValueError:
            continue
        if not analysis.reliable:
            continue
        reliable += 1
        tdoa = loc.range_tdoa(analysis.tdoa_s)
        ok = set()
        for name in COMPARED:
            entry = data[name]
            try:
                position, r0, history = SOLVERS[name](sensors, tdoa, loc.sound_speed,
                                                      return_history=True, **options[name])
                if not np.isfinite(position).all() or not np.isfinite(r0):
                    raise RuntimeError('non-finite estimate')
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                entry['failed'] += 1
                continue
            ok.add(name)
            entry['iterations'].append(len(history) - 1)
            if np.linalg.norm(position - center) >= DIVERGED_M:
                entry['diverged'] += 1
            else:
                entry['errors'].append(np.linalg.norm(position - cfg.true_position))
        # 호출 시간: run.py benchmark_solvers 처럼 warmup 뒤 순서를 섞어 반복 (기록 없이 호출)
        for measured, rounds in ((False, warmup), (True, repeats)):
            for _ in range(rounds):
                for name in rng.permutation(sorted(ok)):
                    start = perf_counter()
                    SOLVERS[name](sensors, tdoa, loc.sound_speed, **options[name])
                    if measured:
                        data[name]['times'].append((perf_counter() - start) * 1e3)
    return len(frames), reliable, data


def summarize(data, reliable, warmup, repeats, seed):
    """solver 별 표 한 줄씩 (CSV 와 그래프에 쓴다)."""
    rows = []
    for name in COMPARED:
        entry = data[name]
        errors = np.asarray(entry['errors'])
        times = np.asarray(entry['times'])
        q25, median, q75 = (np.percentile(times, [25, 50, 75]) if len(times)
                            else (np.nan, np.nan, np.nan))
        rows.append(dict(
            solver=name, ocp=ocp_label(name), reliable_frames=reliable,
            solved=len(entry['iterations']), diverged=entry['diverged'], failed=entry['failed'],
            rmse_mm=np.sqrt(np.mean(errors ** 2)) * 1e3 if len(errors) else np.nan,
            solve_time_ms=median, solve_time_p25_ms=q25, solve_time_p75_ms=q75,
            timing_samples=len(times), timing_warmup=warmup, timing_repeats=repeats,
            timing_seed=seed,
            mean_iterations=np.mean(entry['iterations']) if entry['iterations'] else np.nan,
            max_iterations=max(entry['iterations']) if entry['iterations'] else np.nan))
    return rows


def _style(axis):
    """run.py plot_comparison 끝의 서식 (paper_quality_plot 템플릿) 과 같다."""
    from matplotlib.text import Text
    axis.set_axisbelow(True)
    axis.tick_params(axis='both', labelsize=13, direction='in', width=1, length=5)
    for spine in axis.spines.values():
        spine.set_linewidth(1)
    axis.grid(True, alpha=0.22, linewidth=0.7)
    axis.title.set_fontsize(19)
    axis.xaxis.label.set_fontsize(17)
    axis.yaxis.label.set_fontsize(17)
    for text in axis.texts:
        text.set_fontsize(13)
    legend = axis.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(15)
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_alpha(0.95)
        legend.get_frame().set_edgecolor('0.7')
    for line in axis.lines:
        line.set_linewidth(2.25)
    for text in axis.findobj(match=Text):
        text.set_fontfamily('DejaVu Serif')


def plot_panels(rows, rmse_title, rmse_ylabel):
    """(이름, figure) 세 개: position_rmse, solver_time, iterations."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    labels = ['baseline' if row['solver'] == 'linear_least_squares'
              else row['solver'].replace('_', '\n') for row in rows]
    indices = np.arange(len(rows))
    colors = COLORS[:len(rows)]
    figures = []

    fig, ax = plt.subplots(figsize=(8, 6.4), constrained_layout=True)
    bars = ax.bar(indices, [row['rmse_mm'] for row in rows], color=colors)
    ax.bar_label(bars, fmt='%.4f', padding=4, fontsize=9)
    ax.set(title=rmse_title, ylabel=rmse_ylabel)
    figures.append(('position_rmse', fig, ax))

    fig, ax = plt.subplots(figsize=(8, 6.4), constrained_layout=True)
    times = np.array([row['solve_time_ms'] for row in rows], dtype=float)
    ax.bar(indices, times, color=colors)
    valid = np.isfinite(times)
    if valid.any():
        lower = times - np.array([row['solve_time_p25_ms'] for row in rows])
        upper = np.array([row['solve_time_p75_ms'] for row in rows]) - times
        ax.errorbar(indices[valid], times[valid],
                    yerr=np.vstack((lower[valid], upper[valid])),
                    fmt='none', ecolor='black', capsize=5, label='25–75% range')
        ax.legend(fontsize=8)
    for i in np.flatnonzero(valid):
        ax.annotate(f'{times[i]:.3f}', (i, rows[i]['solve_time_p75_ms']), xytext=(0, 5),
                    textcoords='offset points', ha='center', fontsize=9)
    ax.set(title='Solver time', ylabel='Full call including initialization [ms]')
    figures.append(('solver_time', fig, ax))

    fig, ax = plt.subplots(figsize=(8, 6.4), constrained_layout=True)
    bars = ax.bar(indices, [row['mean_iterations'] for row in rows], color=colors)
    ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    ax.set(title='Solver iterations', ylabel='Mean outer iterations per frame (direct solve: 0)')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    figures.append(('iterations', fig, ax))

    tops = {  # 막대 (시간은 75% 끝) 의 최댓값: 위에 값/발산 글씨가 들어갈 자리를 남긴다
        'position_rmse': [row['rmse_mm'] for row in rows],
        'solver_time': [row['solve_time_p75_ms'] for row in rows],
        'iterations': [row['mean_iterations'] for row in rows],
    }
    noted = any(row['diverged'] and row['solved'] for row in rows)
    for name, _, axis in figures:
        axis.set_xticks(indices, labels, fontsize=8)
        # run.py 는 set_ylim(bottom=0) 뒤 margins 가 먹지 않아 맨 위 값 글씨가 테두리에 닿는다
        values = np.asarray(tops[name], dtype=float)
        top = np.nanmax(values) if np.isfinite(values).any() else 0.0
        headroom = 1.22 if name == 'position_rmse' and noted else 1.12
        axis.set_ylim(0, top * headroom if top > 0 else 1.0)
        axis.grid(axis='y', alpha=0.25)
        for i, row in enumerate(rows):
            if not row['solved']:
                axis.text(i, 0.05, 'FAILED', transform=axis.get_xaxis_transform(),
                          ha='center', color='red', fontsize=8)
            elif name == 'position_rmse' and row['diverged']:
                # 막대 값 위에: RMSE 에서 뺀 발산 프레임 / 푼 프레임 (남은 프레임이 적으면 RMSE 를 믿기 어렵다)
                axis.annotate(f'{row["diverged"]}/{row["solved"]} diverged', (i, row['rmse_mm']),
                              xytext=(0, 22), textcoords='offset points', ha='center',
                              va='bottom', color='red', fontsize=8)
        _style(axis)
    return figures


PANEL_FIELDS = {
    'position_rmse': ['reliable_frames', 'solved', 'diverged', 'failed', 'rmse_mm'],
    'solver_time': ['solve_time_ms', 'solve_time_p25_ms', 'solve_time_p75_ms', 'timing_samples',
                    'timing_warmup', 'timing_repeats', 'timing_seed'],
    'iterations': ['solved', 'mean_iterations', 'max_iterations'],
}


def save_panels(rows, out_dir, rmse_title, rmse_ylabel, extra=None):
    """run.py save_panel_results 처럼 그래프마다 png (300 dpi) 와 같은 값의 csv 를 저장한다."""
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = extra or {}
    for name, fig, _ in plot_panels(rows, rmse_title, rmse_ylabel):
        fig.savefig(out_dir / f'{name}.png', dpi=300)
        plt.close(fig)
        fields = ['solver', 'ocp'] + list(extra) + PANEL_FIELDS[name]
        with open(out_dir / f'{name}.csv', 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore',
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows({**row, **extra} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folders', type=Path, nargs='+',
                        help='비교할 캡처 폴더 (기본: labeled_capture 의 실제 위치 하나인 폴더 전부)')
    parser.add_argument('--out', type=Path, default=OUT_ROOT,
                        help=f'결과 상위 폴더 (기본: {OUT_ROOT.relative_to(ROOT)})')
    parser.add_argument('--warmup', type=int, default=2, help='프레임마다 warmup 호출 (기본: 2)')
    parser.add_argument('--repeats', type=int, default=20,
                        help='프레임마다 시간 재는 호출 (기본: 20)')
    parser.add_argument('--timing-seed', type=int, default=42, help='solver 순서를 섞는 seed')
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('--warmup 은 0 이상, --repeats 는 1 이상이어야 합니다')

    folders = (sorted(p.resolve() for p in args.folders) if args.folders else
               sorted(p for p in LABELED_ROOT.iterdir() if p.is_dir() and any(p.glob('frame_*.csv'))))
    base = load_receiver_config()
    out_root = args.out.resolve()
    per_folder, pooled = [], {name: dict(errors=[], diverged=0, failed=0, iterations=[], times=[])
                              for name in COMPARED}
    pooled_reliable = 0
    for folder in folders:
        cfg = with_label(base, folder)
        if cfg.true_position is None:
            print(f'{folder.name}: 실제 위치가 하나가 아니라 건너뜀')
            continue
        total, reliable, data = evaluate_folder(folder, cfg, args.warmup, args.repeats,
                                                args.timing_seed)
        rows = summarize(data, reliable, args.warmup, args.repeats, args.timing_seed)
        truth = {'true_x_m': f'{cfg.true_position[0]:.3f}', 'true_y_m': f'{cfg.true_position[1]:.3f}'}
        out_dir = out_root / folder.name / SUBDIR
        save_panels(rows, out_dir, 'Position RMSE',
                    'RMSE of ||estimated - true position|| [mm]', truth)
        per_folder.append((folder.name, rows))
        pooled_reliable += reliable
        for name in COMPARED:
            for key in ('iterations', 'times'):
                pooled[name][key] += data[name][key]
            for key in ('diverged', 'failed'):
                pooled[name][key] += data[name][key]
        print(f'{folder.name}  신뢰 {reliable}/{total}프레임  ' + '  '.join(
            f'{("baseline" if r["solver"] == "linear_least_squares" else r["solver"])}: '
            f'RMSE {r["rmse_mm"]:.1f} mm, {r["solve_time_ms"]:.3f} ms, {r["mean_iterations"]:.1f}회'
            + (f' (발산 {r["diverged"]})' if r['diverged'] else '')
            for r in rows) + f'\n  -> {out_dir}')

    if len(per_folder) < 2:
        return 0
    # 전체: RMSE 는 폴더별 RMSE 의 평균, 나머지는 모든 프레임을 모은 값
    rows = summarize(pooled, pooled_reliable, args.warmup, args.repeats, args.timing_seed)
    for i, row in enumerate(rows):
        rmses = np.array([folder_rows[i]['rmse_mm'] for _, folder_rows in per_folder])
        row['rmse_mm'] = np.nanmean(rmses) if np.isfinite(rmses).any() else np.nan
        row['solved'] = sum(folder_rows[i]['solved'] for _, folder_rows in per_folder)
    out_dir = out_root / SUBDIR
    save_panels(rows, out_dir, f'Mean position RMSE ({len(per_folder)} datasets)',
                'Mean of per-dataset RMSE [mm]', {'datasets': len(per_folder)})
    with open(out_dir / 'per_dataset_rmse.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['folder'] + [f'{name}_rmse_mm' for name in COMPARED]
                        + [f'{name}_diverged' for name in COMPARED])
        for name, folder_rows in per_folder:
            writer.writerow([name] + [f'{r["rmse_mm"]:.4f}' for r in folder_rows]
                            + [r['diverged'] for r in folder_rows])
    print(f'전체 ({len(per_folder)}개 폴더) -> {out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
