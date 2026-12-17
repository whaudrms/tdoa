"""라벨 캡처 폴더마다 baseline / gradient descent / newton method / gauss newton 을
results/run (run.py) 과 같은 형식의 막대그래프로 비교한다. 신호처리는 receiver 와 같다.

사용:
    python -m receiver.compare_labeled                     # 실제 위치가 하나인 라벨 폴더 전부
    python -m receiver.compare_labeled --folders real_signal/labeled_capture/20261201_210935_20_15
    python -m receiver.compare_labeled --timeline-only     # 시간 측정 없이 rmse_over_time 만
    python -m receiver.compare_labeled --replot            # 저장된 csv 로 막대그래프만 다시 그림

결과 (기본 results/labeled_capture):
    <폴더>/solver_comparison/
        position_rmse.png/.csv  프레임별 위치 오차의 RMSE. 센서 중심에서 1 m 넘게 벗어난
                                발산 추정은 빼고 계산하고, '발산/푼 프레임' 을 막대 위 빨간 글씨로 적는다
        solver_time.png/.csv    한 번 호출 시간 (초기화 포함) 중앙값 + 25~75% 구간.
                                프레임마다 warmup 뒤 solver 순서를 섞어 repeats 번씩 잰다 (run.py 방식)
        iterations.png/.csv     프레임당 바깥 반복 횟수의 평균 (direct solve: 0)
        summary_table.png/.csv  위 값을 한 표로 (아래 모든 폴더를 합친 표와 같은 형식, RMSE 한 열)
        rmse_over_time.png/.csv 시간 (첫 프레임부터, 보드 주기 0.2 s) 에 따른 프레임별 위치 오차
                                (= 그 프레임의 ||추정 - 실제||). 발산 프레임은 축 위쪽 마커로만 표시
    solver_comparison/          모든 폴더를 합친 같은 세 그래프.
                                RMSE 는 폴더별 RMSE 의 평균, 시간과 반복 횟수는 모든 프레임을 모아서
        summary_table.png/.csv  위 값을 한 표로: 사용 가능/발산/실패 프레임, RMSE (폴더별 평균 과
                                전 프레임), 시간 중앙값 [p25–p75], 반복 평균 (최대)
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
from receiver.replay import BOARD_FRAME_PERIOD_S, solver_ocp, with_label  # noqa: E402

COMPARED = ('linear_least_squares', 'gradient_descent', 'newton_method', 'gauss_newton')
LABELED_ROOT = ROOT / 'real_signal' / 'labeled_capture'
OUT_ROOT = ROOT / 'results' / 'labeled_capture'
SUBDIR = 'solver_comparison'
DIVERGED_M = 1.0  # receiver/replay_labeled.py 의 발산 기준과 같다
# 레이블은 run.py plot_comparison 과 같은 문구. 여러 프레임을 모은 값이라 'RMSE of', 'Mean' 만 붙인다
ERROR_TITLE = 'Position estimation error'
ERROR_LABEL = '||estimated position - true position|| [mm]'
RMSE_LABEL = f'RMSE of {ERROR_LABEL}'
MEAN_RMSE_LABEL = 'Mean of per-dataset RMSE [mm]'
ITERATIONS_LABEL = 'Mean completed outer iterations (direct solve: 0)'
# run.py plot_comparison 과 같은 색 (ColorBrewer)
COLORS = ['#377eb8', '#e41a1c', '#4daf4a', '#ff7f00', '#984ea3', '#a65628']


def ocp_label(name):
    return 'linear_least_square' if name == 'linear_least_squares' else solver_ocp(name)


def evaluate_folder(folder, cfg, warmup, repeats, seed):
    """폴더의 신뢰 프레임마다 네 solver 를 풀어 오차/반복 횟수/호출 시간을 모은다.

    track 에는 프레임마다 (frame_id, 시간 [s], 오차 [m], 'ok'|'diverged'|'failed') 를 쌓는다.
    시간은 폴더 첫 프레임부터 보드 주기 (0.2 s) 로 센다. repeats=0 이면 시간을 재지 않는다.
    """
    signal, loc = cfg.signal, cfg.localization
    sensors = cfg.ordered_sensors
    center = np.asarray(sensors, dtype=float).mean(axis=0)
    options = {name: solver_options(name, solver_ocp(name), loc.lm_lambda) for name in COMPARED}
    rng = np.random.default_rng(seed)
    data = {name: dict(errors=[], diverged=0, failed=0, iterations=[], times=[], track=[])
            for name in COMPARED}
    frames = sorted(Path(folder).glob('frame_*.csv'))
    first_id = int(frames[0].stem.split('_')[1]) if frames else 0
    reliable = 0
    for path in frames:
        frame_id = int(path.stem.split('_')[1])
        seconds = (frame_id - first_id) * BOARD_FRAME_PERIOD_S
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
                entry['track'].append((frame_id, seconds, np.nan, 'failed'))
                continue
            ok.add(name)
            entry['iterations'].append(len(history) - 1)
            error = np.linalg.norm(position - cfg.true_position)
            if np.linalg.norm(position - center) >= DIVERGED_M:
                entry['diverged'] += 1
                entry['track'].append((frame_id, seconds, error, 'diverged'))
            else:
                entry['errors'].append(error)
                entry['track'].append((frame_id, seconds, error, 'ok'))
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
    ax.set(title='Solver iterations', ylabel=ITERATIONS_LABEL)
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


def save_panels(rows, out_dir, rmse_title, rmse_ylabel, extra=None, write_csv=True):
    """run.py save_panel_results 처럼 그래프마다 png (300 dpi) 와 같은 값의 csv 를 저장한다."""
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = extra or {}
    for name, fig, _ in plot_panels(rows, rmse_title, rmse_ylabel):
        fig.savefig(out_dir / f'{name}.png', dpi=300)
        plt.close(fig)
        if not write_csv:
            continue
        fields = ['solver', 'ocp'] + list(extra) + PANEL_FIELDS[name]
        with open(out_dir / f'{name}.csv', 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore',
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows({**row, **extra} for row in rows)


# GD 와 GN 은 같은 해로 수렴해 선이 겹치는 일이 많아 GN 을 점선 + 빈 마커로 그려 둘 다 보이게 한다
TIMELINE_STYLE = {
    'linear_least_squares': dict(marker='o', linestyle='-'),
    'gradient_descent': dict(marker='s', linestyle='-'),
    'newton_method': dict(marker='^', linestyle='-'),
    'gauss_newton': dict(marker='D', linestyle='--', markerfacecolor='none'),
}


def display_name(name):
    return 'baseline' if name == 'linear_least_squares' else name.replace('_', ' ')


def plot_timeline(data):
    """시간에 따른 프레임별 RMSE (= ||추정 - 실제||). 막대그래프의 RMSE 는 이 점들의 RMS 다.

    발산 (센서 중심에서 1 m 이상, 오차가 km 단위까지 간다) 과 실패 프레임은 축에 담지 않고
    위쪽 회색 띠에 마커만 찍는다. 그래서 선은 그 프레임에서 끊긴다.
    범례는 오른쪽 위 (회색 띠 바로 아래) 에 한 칸으로 둔다. 데이터를 가리지 않도록 범례 높이를
    실제로 잰 뒤 그만큼 y 축 위쪽 여유를 늘린다.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10, 6.4), constrained_layout=True)
    in_range = [error for name in COMPARED for *_, error, status in data[name]['track']
                if status == 'ok']
    data_max = max(in_range) * 1e3 if in_range else 1.0
    flagged = [name for name in COMPARED if any(s != 'ok' for *_, s in data[name]['track'])]
    lines, tracks = [], {}
    for i, name in enumerate(COMPARED):
        track = data[name]['track']
        seconds = np.array([t for _, t, _, _ in track])
        status = np.array([s for *_, s in track])
        tracks[name] = seconds, status
        errors = np.where(status == 'ok', [e for _, _, e, _ in track], np.nan) * 1e3
        lines += ax.plot(seconds, errors, color=COLORS[i], markersize=5,
                         label=display_name(name), **TIMELINE_STYLE[name])
    if flagged:
        lines.append(Line2D([], [], linestyle='none', marker='s', markersize=10, color='0.85',
                            label='Off scale (diverged / failed)'))
    ax.set(xlabel='Time [s]',
           ylabel=ERROR_LABEL)
    legend = ax.legend(handles=lines, loc='upper right', ncol=1)
    _style(ax)
    for text in legend.get_texts():  # 범례를 좁게: _style 의 15 보다 작게
        text.set_fontsize(12)
    for line in lines[:len(COMPARED)]:
        line.set_linewidth(1.8)

    # 범례 높이 (축 높이 대비) 를 재서, 범례 아래 끝이 가장 큰 값보다 위에 오도록 y 축 위쪽을 정한다
    fig.canvas.draw()
    legend_frac = legend.get_window_extent().height / ax.get_window_extent().height
    band_frac = 0.1 if flagged else 0.0  # 맨 위 회색 띠 (축 밖 프레임 표시) 의 비율
    top = max(data_max * 1.22, data_max / (1 - band_frac - legend_frac - 0.05))
    band = (1 - band_frac) * top
    ax.set_ylim(0, top)
    legend.set_bbox_to_anchor((1.0, 1 - band_frac))
    if flagged:
        ax.axhspan(band, top, color='0.9', zorder=0)
        rows_y = (np.linspace(0.93, 0.97, len(flagged)) * top if len(flagged) > 1
                  else [0.95 * top])
        for name in flagged:
            seconds, status = tracks[name]
            color = COLORS[COMPARED.index(name)]
            for kind, marker in (('diverged', TIMELINE_STYLE[name]['marker']), ('failed', 'x')):
                mask = status == kind
                if mask.any():
                    ax.plot(seconds[mask], np.full(mask.sum(), rows_y[flagged.index(name)]),
                            linestyle='none', marker=marker, markersize=6, color=color,
                            markerfacecolor='none' if kind == 'diverged' else color)
    return fig


def save_timeline(data, out_dir):
    """rmse_over_time.png (300 dpi) 와 같은 값의 csv (프레임마다 한 줄)."""
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plot_timeline(data)
    fig.savefig(out_dir / 'rmse_over_time.png', dpi=300)
    plt.close(fig)
    with open(out_dir / 'rmse_over_time.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['frame_id', 'time_s'] + [f'{name}_{field}' for name in COMPARED
                                                   for field in ('error_mm', 'status')])
        for entries in zip(*(data[name]['track'] for name in COMPARED)):
            frame_id, seconds = entries[0][:2]
            writer.writerow([frame_id, f'{seconds:.1f}'] + [
                value for _, _, error, status in entries
                for value in (f'{error * 1e3:.4f}' if np.isfinite(error) else '', status)])


def load_rows(out_dir):
    """save_panels 가 쓴 세 csv 를 solver 별 한 줄로 합친다 (plot_panels 에 쓰는 값만 숫자로)."""
    rows = {}
    for name in PANEL_FIELDS:
        with open(out_dir / f'{name}.csv', newline='', encoding='utf-8') as stream:
            for record in csv.DictReader(stream):
                rows.setdefault(record['solver'], {}).update(record)
    numbers = {'rmse_mm': float, 'solve_time_ms': float, 'solve_time_p25_ms': float,
               'solve_time_p75_ms': float, 'mean_iterations': float, 'solved': int, 'diverged': int}
    return [{**row, **{key: cast(row[key]) for key, cast in numbers.items()}}
            for row in (rows[name] for name in COMPARED)]


SUMMARY_FIELDS = ['solver', 'ocp', 'datasets', 'frames', 'usable_frames', 'diverged', 'failed',
                  'rmse_mean_of_datasets_mm', 'rmse_all_frames_mm', 'solve_time_ms',
                  'solve_time_p25_ms', 'solve_time_p75_ms', 'mean_iterations', 'max_iterations']
# 폴더 하나: 두 RMSE 가 같아 rmse_mm 하나만 두고 실제 위치를 남긴다
FOLDER_SUMMARY_FIELDS = ['solver', 'ocp', 'true_x_m', 'true_y_m', 'frames', 'usable_frames',
                         'diverged', 'failed', 'rmse_mm', 'solve_time_ms', 'solve_time_p25_ms',
                         'solve_time_p75_ms', 'mean_iterations', 'max_iterations']


def summary_rows(out_dir):
    """save_panels 의 세 csv 로 요약 표의 줄을 만든다. (rows, 모든 폴더를 합친 표인지).

    합친 표의 전 프레임 RMSE 는 폴더별 RMSE 와 사용 가능 프레임 수 n 으로 sqrt(Σ n·RMSE² / Σ n).
    폴더별 RMSE² 가 그 폴더 오차 제곱의 평균이라 프레임 오차를 모아 다시 잰 값과 같다.
    """
    rows = []
    for row in load_rows(out_dir):
        rows.append(dict(
            solver=row['solver'], ocp=row['ocp'], frames=int(row['reliable_frames']),
            usable_frames=row['solved'] - row['diverged'], diverged=row['diverged'],
            failed=int(row['failed']), rmse_mm=row['rmse_mm'],
            solve_time_ms=row['solve_time_ms'], solve_time_p25_ms=row['solve_time_p25_ms'],
            solve_time_p75_ms=row['solve_time_p75_ms'], mean_iterations=row['mean_iterations'],
            max_iterations=int(row['max_iterations']),
            true_x_m=row.get('true_x_m'), true_y_m=row.get('true_y_m')))
    per_dataset = out_dir / 'per_dataset_rmse.csv'
    if not per_dataset.exists():  # 폴더 하나
        return rows, False
    with open(per_dataset, newline='', encoding='utf-8') as stream:
        folders = [record['folder'] for record in csv.DictReader(stream)]
    pooled = {name: [0.0, 0] for name in COMPARED}  # Σ n·RMSE², Σ n
    for folder in folders:
        with open(out_dir.parent / folder / SUBDIR / 'position_rmse.csv', newline='',
                  encoding='utf-8') as stream:
            for record in csv.DictReader(stream):
                usable = int(record['solved']) - int(record['diverged'])
                if usable:
                    pooled[record['solver']][0] += usable * float(record['rmse_mm']) ** 2
                    pooled[record['solver']][1] += usable
    for row in rows:
        squares, count = pooled[row['solver']]
        row.update(datasets=len(folders), rmse_mean_of_datasets_mm=row['rmse_mm'],
                   rmse_all_frames_mm=np.sqrt(squares / count) if count else np.nan)
    return rows, True


def save_summary_table(out_dir):
    """요약 표를 summary_table.csv 와 summary_table.png (300 dpi) 로 저장한다.

    모든 폴더를 합친 표는 RMSE 를 폴더별 평균과 전 프레임 두 열로, 폴더 하나는 한 열로 적는다.
    """
    import matplotlib.pyplot as plt
    rows, aggregate = summary_rows(out_dir)
    fields = SUMMARY_FIELDS if aggregate else FOLDER_SUMMARY_FIELDS
    with open(out_dir / 'summary_table.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore',
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    def share(count, total):
        return f'{count} ({count / total * 100:.1f}%)' if count else '0'

    rmse_header = (['RMSE [mm]\n(mean of datasets)', 'RMSE [mm]\n(all frames)'] if aggregate
                   else ['RMSE [mm]'])
    header = (['Solver', 'Usable frames', 'Diverged', 'Failed'] + rmse_header
              + ['Solve time [ms]\nmedian [p25–p75]', 'Iterations\nmean (max)'])
    cells = []
    for row in rows:
        rmses = ([row['rmse_mean_of_datasets_mm'], row['rmse_all_frames_mm']] if aggregate
                 else [row['rmse_mm']])
        cells.append(
            [display_name(row['solver']),
             f'{row["usable_frames"]} / {row["frames"]} '
             f'({row["usable_frames"] / row["frames"] * 100:.1f}%)',
             share(row['diverged'], row['frames']), share(row['failed'], row['frames'])]
            + [f'{value:.1f}' for value in rmses]
            + [f'{row["solve_time_ms"]:.3f} [{row["solve_time_p25_ms"]:.3f}'
               f'–{row["solve_time_p75_ms"]:.3f}]',
               '0 (direct solve)' if row['solver'] == 'linear_least_squares'
               else f'{row["mean_iterations"]:.1f} ({row["max_iterations"]})'])

    fig, ax = plt.subplots(figsize=(13, 2.9))
    ax.axis('off')
    table = ax.table(cellText=cells, colLabels=header, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.auto_set_column_width(list(range(len(header))))
    table.scale(1, 2.1)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('0.75')
        if r == 0:
            cell.set_facecolor('0.9')
            cell.set_text_props(weight='bold')
            cell.set_height(cell.get_height() * 1.35)
            continue
        row = rows[r - 1]
        if c == 0:  # 막대그래프와 같은 색으로 solver 를 잇는다
            cell.set_text_props(color=COLORS[r - 1], weight='bold')
        elif (c == 2 and row['diverged']) or (c == 3 and row['failed']):
            cell.set_text_props(color='red')  # 막대그래프의 빨간 'diverged' 표시와 같은 뜻
    frames = rows[0]['frames']
    if aggregate:
        title = f'Solver comparison summary ({rows[0]["datasets"]} datasets, {frames} reliable frames)'
    else:
        title = (f'Solver comparison summary: {out_dir.parent.name}\n'
                 f'true position ({float(rows[0]["true_x_m"]):.2f}, '
                 f'{float(rows[0]["true_y_m"]):.2f}) m, {frames} reliable frames')
    ax.set_title(title, fontsize=14, pad=4)
    fig.text(0.5, 0.02, f'Diverged: estimate ≥ {DIVERGED_M:g} m from the sensor center.  '
             'Failed: solver error or non-finite estimate.  '
             'RMSE uses usable frames only (diverged and failed excluded).',
             ha='center', fontsize=9, color='0.3')
    fig.savefig(out_dir / 'summary_table.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def replot(out_dirs):
    """시간을 다시 재지 않고 저장된 csv 값으로 막대그래프 png 만 다시 그린다 (레이블 수정용)."""
    for out_dir in out_dirs:
        if not (out_dir / 'position_rmse.csv').exists():
            continue
        rows = load_rows(out_dir)
        datasets = rows[0].get('datasets')
        if datasets:  # 모든 폴더를 합친 그래프
            save_panels(rows, out_dir, f'{ERROR_TITLE} ({datasets} datasets)', MEAN_RMSE_LABEL,
                        write_csv=False)
            save_summary_table(out_dir)
        else:
            save_panels(rows, out_dir, ERROR_TITLE, RMSE_LABEL, write_csv=False)
            save_summary_table(out_dir)
        print(f'다시 그림 -> {out_dir}')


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
    parser.add_argument('--timeline-only', action='store_true',
                        help='시간을 재지 않고 rmse_over_time 만 만든다 (다른 그래프는 그대로 둔다)')
    parser.add_argument('--replot', action='store_true',
                        help='계산 없이 저장된 csv 로 막대그래프 png 만 다시 그린다')
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('--warmup 은 0 이상, --repeats 는 1 이상이어야 합니다')

    folders = (sorted(p.resolve() for p in args.folders) if args.folders else
               sorted(p for p in LABELED_ROOT.iterdir() if p.is_dir() and any(p.glob('frame_*.csv'))))
    base = load_receiver_config()
    out_root = args.out.resolve()
    if args.replot:
        replot([out_root / folder.name / SUBDIR for folder in folders] + [out_root / SUBDIR])
        return 0
    per_folder, pooled = [], {name: dict(errors=[], diverged=0, failed=0, iterations=[], times=[])
                              for name in COMPARED}
    pooled_reliable = 0
    for folder in folders:
        cfg = with_label(base, folder)
        if cfg.true_position is None:
            print(f'{folder.name}: 실제 위치가 하나가 아니라 건너뜀')
            continue
        warmup, repeats = (0, 0) if args.timeline_only else (args.warmup, args.repeats)
        total, reliable, data = evaluate_folder(folder, cfg, warmup, repeats, args.timing_seed)
        rows = summarize(data, reliable, args.warmup, args.repeats, args.timing_seed)
        truth = {'true_x_m': f'{cfg.true_position[0]:.3f}', 'true_y_m': f'{cfg.true_position[1]:.3f}'}
        out_dir = out_root / folder.name / SUBDIR
        save_timeline(data, out_dir)
        if args.timeline_only:
            print(f'{folder.name}  신뢰 {reliable}/{total}프레임 -> {out_dir / "rmse_over_time.png"}')
            continue
        save_panels(rows, out_dir, ERROR_TITLE, RMSE_LABEL, truth)
        save_summary_table(out_dir)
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
    save_panels(rows, out_dir, f'{ERROR_TITLE} ({len(per_folder)} datasets)', MEAN_RMSE_LABEL,
                {'datasets': len(per_folder)})
    with open(out_dir / 'per_dataset_rmse.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['folder'] + [f'{name}_rmse_mm' for name in COMPARED]
                        + [f'{name}_diverged' for name in COMPARED])
        for name, folder_rows in per_folder:
            writer.writerow([name] + [f'{r["rmse_mm"]:.4f}' for r in folder_rows]
                            + [r['diverged'] for r in folder_rows])
    save_summary_table(out_dir)
    print(f'전체 ({len(per_folder)}개 폴더) -> {out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
