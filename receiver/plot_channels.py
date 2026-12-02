"""receiver.py 가 저장한 프레임 CSV 를 신호처리해서 채널별 파형으로 보여준다.

configs/receiver.yaml 의 sensors.sK.pin 에 해당하는 채널만 골라 쓴다 (CSV 에는 보드의 모든 채널).
각 채널은 실제 샘플 시각(보드 변환 순서 k: n / 200kHz + k * 1us)으로 그리고,
대역통과 신호 + Hilbert 포락선 + 포락선 피크 + 기준 센서(config 의 reference) 대비 TDOA 를 표시한다.
신호처리/위치 추정 설정은 configs/receiver.yaml (--config 로 변경).

    python3 receiver/plot_channels.py real_signal/due_capture/<시각>            # 폴더: <- -> 로 프레임 이동
    python3 receiver/plot_channels.py <폴더>/frame_000003.csv --zoom 3.3 3.7   # 펄스 부근 확대
    python3 receiver/plot_channels.py <폴더> --summary                          # 전체 프레임 TDOA 통계
    python3 receiver/plot_channels.py <폴더> --save out.png                     # 창 없이 그림 파일로 저장
    python3 receiver/plot_channels.py <폴더> --plane                            # 센서 평면(TDOA 쌍곡선 + 위치) 창 추가
    python3 receiver/plot_channels.py <폴더> --raw-window                       # 신호처리 전 원본 ADC 창 추가
    python3 receiver/plot_channels.py <폴더> --summary --plane                  # 전체 프레임 추정 위치 분포
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from receiver import (CHANNEL_STEP_S, ChannelPlot, channel_labels, Summary, add_processing_args,  # noqa: E402
                      channel_times, load_config, position_plot, process_frame,
                      RawPlot, load_frame_csv, select_channels, update_position_plot)
from configs.loader import ConfigError  # noqa: E402


def load_selected(path, cfg):
    """CSV 에서 cfg 센서 핀의 채널만 고른다. (samples, slots, 모든 채널 samples, pins)."""
    raw, pins = load_frame_csv(path)
    try:
        samples, slots = select_channels(raw, pins, cfg)
    except ConfigError as exc:
        raise SystemExit(f'{path.name}: {exc}')
    return samples, slots, raw, pins


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path, help='프레임 CSV 파일 또는 그 폴더')
    parser.add_argument('--frame', type=int, default=0, help='처음 표시할 프레임 순번 (0부터)')
    parser.add_argument('--zoom', nargs=2, type=float, metavar=('START', 'END'),
                        help='표시할 시간 구간 [ms]')
    parser.add_argument('--channel-step-us', type=float, default=CHANNEL_STEP_S * 1e6,
                        help='채널 간 샘플 시각 차이 [us], 0 이면 보정 없음 (기본: 1.0)')
    parser.add_argument('--summary', action='store_true',
                        help='그래프 없이 모든 프레임을 처리해 TDOA 와 통계만 출력')
    parser.add_argument('--save', type=Path, help='창을 띄우지 않고 --frame 프레임을 이 파일로 저장')
    parser.add_argument('--plane', action='store_true',
                        help='센서 평면 창 추가: 프레임의 TDOA 쌍곡선과 추정 위치 '
                             '(--summary 와 함께 쓰면 전체 추정 위치 분포, --save 면 <이름>_plane 파일)')
    add_processing_args(parser)
    args = parser.parse_args()

    files = sorted(args.path.glob('frame_*.csv')) if args.path.is_dir() else [args.path]
    if not files:
        parser.error(f'{args.path} 에 frame_*.csv 가 없습니다')
    if not 0 <= args.frame < len(files):
        parser.error(f'--frame 은 0 ~ {len(files) - 1} 이어야 합니다')
    step_s = args.channel_step_us * 1e-6
    cfg = load_config(args, parser)

    if args.save:
        import matplotlib
        matplotlib.use('Agg')

    if args.summary:
        summary = Summary()
        for path in files:
            print(path.name)
            samples, slots, _, _ = load_selected(path, cfg)
            summary.add(*process_frame(samples, cfg, step_s, slots))
        summary.print(cfg)
        if args.plane:
            plane = position_plot(cfg, trail=0, interactive=False)
            plane.show_all(summary.positions, f'{args.path.name}: {len(summary.positions)}/'
                                              f'{summary.total} frames localized')
            if args.save:
                save_figure(plane.fig, plane_path(args.save))
            else:
                plane.plt.show()
        return

    import matplotlib.pyplot as plt
    for key, arrow in (('keymap.back', 'left'), ('keymap.forward', 'right')):
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k != arrow]  # 프레임 이동용으로 비움

    plot = raw_plot = None
    plane = position_plot(cfg, trail=0, interactive=False) if args.plane else None
    state = {'index': args.frame}

    def show(index):
        nonlocal plot, raw_plot
        samples, slots, raw, pins = load_selected(files[index], cfg)
        if plot is None:
            plot = ChannelPlot(len(samples), interactive=False, labels=channel_labels(cfg))
        print(files[index].name)
        analysis, position = process_frame(samples, cfg, step_s, slots)
        title = files[index].name
        if position is not None:
            title += f'   x={position[0]:+.4f} m  y={position[1]:+.4f} m'
        if len(files) > 1:
            title += f'   [{index + 1}/{len(files)}]  <- -> to navigate'
        plot.update(channel_times(*samples.shape, step_s, slots), samples, title, args.zoom,
                    None if args.raw else analysis)
        if args.raw_window:
            if raw_plot is None:
                raw_plot = RawPlot(pins, cfg, interactive=False)
            raw_plot.update(raw, pins, files[index].name, args.zoom, step_s)
        if plane is not None:
            update_position_plot(plane, cfg, analysis, position, files[index].name)
            plane.fig.canvas.draw_idle()

    def on_key(event):
        step = {'right': 1, 'left': -1}.get(event.key)
        if step:
            state['index'] = (state['index'] + step) % len(files)
            show(state['index'])

    show(state['index'])
    if args.save:
        save_figure(plot.fig, args.save)
        if plane is not None:
            save_figure(plane.fig, plane_path(args.save))
        if raw_plot is not None:
            save_figure(raw_plot.fig, suffixed(args.save, 'raw'))
        return
    for figure in [plot.fig] + [p.fig for p in (plane, raw_plot) if p is not None]:
        figure.canvas.mpl_connect('key_press_event', on_key)
    plot.plt.show()


def suffixed(path, tag):
    return path.with_name(f'{path.stem}_{tag}{path.suffix}')


def plane_path(path):
    return suffixed(path, 'plane')


def save_figure(figure, path):
    figure.savefig(path, dpi=150)
    print(f'저장: {path}')


if __name__ == '__main__':
    main()
