"""receiver.py 가 저장한 프레임 CSV 를 신호처리해서 채널별 파형으로 보여준다.

각 채널은 실제 샘플 시각(CH k = n / 200kHz + k * 1us)으로 그리고,
대역통과 신호 + Hilbert 포락선 + 포락선 피크 + s1 기준 TDOA 를 표시한다.

    python3 receiver/plot_channels.py real_signal/due_capture/<시각>            # 폴더: <- -> 로 프레임 이동
    python3 receiver/plot_channels.py <폴더>/frame_000003.csv --zoom 3.3 3.7   # 펄스 부근 확대
    python3 receiver/plot_channels.py <폴더> --summary                          # 전체 프레임 TDOA 통계
    python3 receiver/plot_channels.py <폴더> --save out.png                     # 창 없이 그림 파일로 저장
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from receiver import (CHANNEL_STEP_S, ChannelPlot, add_processing_args,  # noqa: E402
                      analyze_frame, channel_times, format_tdoa, print_tdoa_summary)


def load_frame_csv(path):
    with open(path, encoding='utf-8') as stream:
        columns = stream.readline().strip().split(',')
    picked = [i for i, name in enumerate(columns) if name.endswith('_amplitude')]
    if 'time_s' not in columns or not picked:
        raise ValueError(f'{path}: time_s, s1_amplitude ... 열이 필요합니다')
    return np.loadtxt(path, delimiter=',', skiprows=1, usecols=picked).T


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
    add_processing_args(parser)
    args = parser.parse_args()

    files = sorted(args.path.glob('frame_*.csv')) if args.path.is_dir() else [args.path]
    if not files:
        parser.error(f'{args.path} 에 frame_*.csv 가 없습니다')
    if not 0 <= args.frame < len(files):
        parser.error(f'--frame 은 0 ~ {len(files) - 1} 이어야 합니다')
    step_s = args.channel_step_us * 1e-6

    def analyze(samples):
        try:
            return analyze_frame(samples, args.low_hz, args.high_hz,
                                 args.search_range_ms, step_s)
        except ValueError as exc:
            print(f'  신호처리 실패: {exc}')
            return None

    if args.summary:
        tdoas = []
        for path in files:
            analysis = analyze(load_frame_csv(path))
            if analysis is None:
                continue
            print(f'{path.name}  {format_tdoa(analysis)}')
            if analysis.reliable:
                tdoas.append(analysis.tdoa_s)
        print_tdoa_summary(tdoas, len(files))
        return

    if args.save:
        import matplotlib
        matplotlib.use('Agg')

    import matplotlib.pyplot as plt
    for key, arrow in (('keymap.back', 'left'), ('keymap.forward', 'right')):
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k != arrow]  # 프레임 이동용으로 비움

    plot = None
    state = {'index': args.frame}

    def show(index):
        nonlocal plot
        samples = load_frame_csv(files[index])
        if plot is None:
            plot = ChannelPlot(len(samples), interactive=False)
        analysis = analyze(samples)
        if analysis is not None:
            print(f'{files[index].name}  {format_tdoa(analysis)}')
        nav = f'   [{index + 1}/{len(files)}]  <- -> to navigate' if len(files) > 1 else ''
        plot.update(channel_times(*samples.shape, step_s), samples,
                    f'{files[index].name}{nav}', args.zoom,
                    None if args.raw else analysis)

    def on_key(event):
        step = {'right': 1, 'left': -1}.get(event.key)
        if step:
            state['index'] = (state['index'] + step) % len(files)
            show(state['index'])

    show(state['index'])
    if args.save:
        plot.fig.savefig(args.save, dpi=150)
        print(f'저장: {args.save}')
        return
    plot.fig.canvas.mpl_connect('key_press_event', on_key)
    plot.plt.show()


if __name__ == '__main__':
    main()
