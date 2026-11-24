"""Arduino Due 4채널 TDOA 프레임 수신기 (arduino.c 펌웨어용).

Native USB 포트에서 프레임을 받아 프레임마다 CSV 한 개로 저장합니다.
CSV 열은 time_s, s1_amplitude ~ s4_amplitude 이며 그대로
``python3 tdoa.py --csv <파일>`` 에 넣을 수 있습니다.

채널 대응 (Due 는 핀 번호와 ADC 채널 번호가 반대):
    s1 = ADC CH0 = A7,  s2 = CH1 = A6,  s3 = CH2 = A5,  s4 = CH3 = A4

프레임 형식 (little-endian):
    "TDOA" | frame_id u32 | sample_count u16 | channel_count u8 | flags u8 |
    payload_bytes u32 | payload: u16 x (sample_count * channel_count), 채널 교대 저장
    각 u16 의 상위 4bit 는 채널 번호 태그, 하위 12bit 는 ADC 값.

실제 샘플 시각: ADC 하나가 트리거마다 CH0 -> CH3 을 차례로 변환하므로
    CH k 의 n 번째 샘플 시각 = n / 200kHz + k * CHANNEL_STEP_S
CSV 의 time_s 는 CH0 기준 시각이다.

신호처리 (프레임마다, analyze_frame):
    DC 제거 -> 대역통과(기본 30~50kHz) -> Hilbert 포락선 -> s1 기준 포락선 교차상관 TDOA
    (signal_process.tdoa_signal_processing.process_measurement 재사용)
    여기에 채널 간 샘플 시각 차이(k * CHANNEL_STEP_S)를 더해 실제 시각 기준으로 보정한다.
    저장 시 프레임별 결과를 tdoa.csv 에 함께 기록한다.
"""

import argparse
import struct
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

MAGIC = b'TDOA'
HEADER = struct.Struct('<4sIHBBI')  # 16 bytes
SAMPLE_RATE_HZ = 200_000.0
ADC_MASK = 0x0FFF
# 채널 간 변환 간격: 21 ADC clock @ 21MHz. 같은 신호를 4채널에 넣은
# 캡처(20261124_170805, 88프레임)에서 1.000 +- 0.008 us 로 측정.
CHANNEL_STEP_S = 1.0e-6
CHANNEL_PINS = ('A7', 'A6', 'A5', 'A4')  # ADC CH0..CH3
MAX_PAYLOAD = 1 << 20  # 헤더가 깨졌을 때 거대한 read 를 막는 상한

DUE_VID = 0x2341
DUE_NATIVE_PID = 0x003E  # Programming port 는 0x003D

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 루트

SOUND_SPEED = 343.0  # m/s, 거리차 표시용
LOW_HZ, HIGH_HZ = 30_000.0, 50_000.0
MIN_SNR = 5.0  # 포락선 피크 / 포락선 중앙값. 이보다 낮은 채널의 TDOA 는 신뢰하지 않음


class FrameError(Exception):
    """프레임 헤더/페이로드가 형식에 맞지 않음. 다음 MAGIC 에서 다시 동기화한다."""


@dataclass
class Frame:
    frame_id: int
    flags: int
    samples: np.ndarray  # shape (channel_count, sample_count), 12bit ADC 값

    @property
    def time_s(self):
        """CH0 기준 샘플 시각, shape (sample_count,)."""
        return np.arange(self.samples.shape[1]) / SAMPLE_RATE_HZ

    def channel_time_s(self, step_s=CHANNEL_STEP_S):
        """채널별 실제 샘플 시각, shape (channel_count, sample_count)."""
        return channel_times(*self.samples.shape, step_s)


def channel_times(channel_count, sample_count, step_s=CHANNEL_STEP_S):
    base = np.arange(sample_count) / SAMPLE_RATE_HZ
    return base[None, :] + step_s * np.arange(channel_count)[:, None]


@dataclass
class Analysis:
    filtered: np.ndarray      # (channel, sample) 대역통과 신호
    envelope: np.ndarray      # (channel, sample) Hilbert 포락선
    peak_times_s: np.ndarray  # (channel,) 포락선 피크의 실제 시각 (채널 보정 포함)
    tdoa_s: np.ndarray        # (channel - 1,) s1 기준 도달 시간차, 양수면 s1 보다 늦게 도착
    snr: np.ndarray           # (channel,) 포락선 피크 / 포락선 중앙값

    @property
    def reliable(self):
        return bool((self.snr >= MIN_SNR).all())


def analyze_frame(samples, low_hz=LOW_HZ, high_hz=HIGH_HZ, search_range_ms=None,
                  step_s=CHANNEL_STEP_S):
    """한 프레임 (channel, sample) 을 신호처리해 채널 보정된 TDOA 를 구한다."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from signal_process.tdoa_signal_processing import process_measurement

    channel_count, sample_count = samples.shape
    base_time = np.arange(sample_count) / SAMPLE_RATE_HZ
    result = process_measurement(base_time, samples, low_hz, high_hz, search_range_ms)
    # CH k 의 샘플 n 은 실제로 n/fs + k*step 에 측정됐다. 같은 샘플 번호로 맞춘
    # 상관 결과에 이 차이를 더해야 실제 도달 시간차가 된다.
    offsets = step_s * np.arange(channel_count)
    envelope = result['envelope']
    peak_values = envelope[np.arange(channel_count), result['peaks']]
    noise = np.median(envelope, axis=1)
    snr = peak_values / np.maximum(noise, np.finfo(float).eps)
    return Analysis(result['filtered'], envelope, result['peak_times'] + offsets,
                    result['tdoa'] + offsets[1:], snr)


def format_tdoa(analysis, sound_speed=SOUND_SPEED):
    parts = [f's{i}: {t * 1e6:+7.2f}us ({t * sound_speed * 1e3:+6.1f}mm)'
             for i, t in enumerate(analysis.tdoa_s, 2)]
    flag = '' if analysis.reliable else f'  [SNR<{MIN_SNR:g}: 신뢰 낮음]'
    return '  '.join(parts) + flag


def read_exact(stream, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            raise TimeoutError(f'{size} 바이트 중 {len(buf)} 바이트만 수신')
        buf += chunk
    return bytes(buf)


def sync(stream, max_skip=2 * MAX_PAYLOAD):
    """MAGIC 이 나올 때까지 읽는다. 건너뛴 바이트 수를 돌려준다."""
    window = read_exact(stream, len(MAGIC))
    skipped = 0
    while window != MAGIC:
        if skipped >= max_skip:
            raise FrameError(f'{skipped} 바이트 안에서 MAGIC 을 찾지 못함')
        window = window[1:] + read_exact(stream, 1)
        skipped += 1
    return skipped


def decode_payload(data, sample_count, channel_count):
    raw = np.frombuffer(data, dtype='<u2').reshape(sample_count, channel_count)
    tags = raw >> 12
    expected = np.arange(channel_count, dtype=raw.dtype)
    bad = np.flatnonzero((tags != expected).any(axis=1))
    if bad.size:
        row = bad[0]
        raise FrameError(f'채널 태그 불일치: 샘플 {row} 의 태그 {tags[row].tolist()}, '
                         f'기대값 {expected.tolist()} (총 {bad.size}개 샘플)')
    return (raw & ADC_MASK).T.copy()


def read_frame(stream):
    """프레임 하나를 읽는다. (Frame, 동기화 중 건너뛴 바이트 수) 를 돌려준다."""
    skipped = sync(stream)
    _, frame_id, sample_count, channel_count, flags, payload_bytes = HEADER.unpack(
        MAGIC + read_exact(stream, HEADER.size - len(MAGIC)))
    if not 1 <= channel_count <= 16 or sample_count == 0:
        raise FrameError(f'잘못된 헤더: sample_count={sample_count}, channel_count={channel_count}')
    if payload_bytes != 2 * sample_count * channel_count or payload_bytes > MAX_PAYLOAD:
        raise FrameError(f'payload_bytes={payload_bytes} 가 '
                         f'{sample_count}x{channel_count}x2 와 맞지 않음')
    samples = decode_payload(read_exact(stream, payload_bytes), sample_count, channel_count)
    return Frame(frame_id, flags, samples), skipped


def save_csv(frame, path):
    columns = ['time_s'] + [f's{i}_amplitude' for i in range(1, len(frame.samples) + 1)]
    table = np.column_stack([frame.time_s, frame.samples.T])
    np.savetxt(path, table, delimiter=',', header=','.join(columns), comments='',
               fmt=['%.6f'] + ['%d'] * len(frame.samples))


def find_due_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for port in ports:
        if port.vid == DUE_VID and port.pid == DUE_NATIVE_PID:
            return port.device
    found = ', '.join(f'{p.device} ({p.description})' for p in ports) or '없음'
    raise SystemExit(f'Arduino Due Native USB 포트를 찾지 못했습니다. 연결된 포트: {found}\n'
                     '--port 로 직접 지정하세요. (Programming Port 가 아니라 Native USB 에 연결)')


def channel_label(index):
    pin = CHANNEL_PINS[index] if index < len(CHANNEL_PINS) else '?'
    return f's{index + 1} (CH{index}, {pin})'


class ChannelPlot:
    """채널마다 subplot 하나씩, 각 채널의 실제 샘플 시각으로 그린다.

    analysis 를 넘기면 대역통과 신호 + 포락선 + 피크 시각을, 없으면 원본 ADC 값을 그린다.
    """

    def __init__(self, channel_count, interactive=True):
        import matplotlib.pyplot as plt
        self.plt = plt
        if interactive:
            plt.ion()
        self.fig, axes = plt.subplots(channel_count, 1, sharex=True, figsize=(11, 8),
                                      constrained_layout=True)
        self.axes = np.atleast_1d(axes)
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        self.lines, self.envelopes, self.peaks, self.notes = [], [], [], []
        for i, ax in enumerate(self.axes):
            color = colors[i % len(colors)]
            self.lines.append(ax.plot([], [], lw=0.7, color=color)[0])
            self.envelopes.append(ax.plot([], [], lw=1.4, color='black', alpha=0.75)[0])
            self.peaks.append(ax.axvline(0, color='black', ls='--', lw=0.9, visible=False))
            self.notes.append(ax.text(0.995, 0.92, '', transform=ax.transAxes,
                                      ha='right', va='top', fontsize=8))
            ax.set_ylabel(channel_label(i))
            ax.grid(alpha=0.3)
        self.axes[-1].set_xlabel('time [ms]')

    def update(self, times_s, samples, title='', xlim_ms=None, analysis=None):
        t_ms = times_s * 1e3
        lo, hi = (t_ms.min(), t_ms.max()) if xlim_ms is None else xlim_ms
        signals = samples if analysis is None else analysis.filtered
        for k, (ax, t, signal) in enumerate(zip(self.axes, t_ms, signals)):
            self.lines[k].set_data(t, signal)
            shown = (t >= lo) & (t <= hi)
            visible = [signal[shown]]
            if analysis is None:
                self.envelopes[k].set_data([], [])
                self.peaks[k].set_visible(False)
                self.notes[k].set_text('')
            else:
                env = analysis.envelope[k]
                self.envelopes[k].set_data(t, env)
                visible.append(env[shown])
                peak_ms = analysis.peak_times_s[k] * 1e3
                self.peaks[k].set_xdata([peak_ms, peak_ms])
                self.peaks[k].set_visible(True)
                note = f'peak {peak_ms:.4f} ms   SNR {analysis.snr[k]:.0f}'
                if k:
                    note += f'   TDOA {analysis.tdoa_s[k - 1] * 1e6:+.2f} us'
                self.notes[k].set_text(note)
            visible = np.concatenate(visible)
            if visible.size:
                pad = max(5.0, 0.08 * np.ptp(visible))
                ax.set_ylim(visible.min() - pad, visible.max() + pad)
        self.axes[0].set_xlim(lo, hi)
        self.fig.suptitle(title)
        self.fig.canvas.draw_idle()

    def pause(self):
        self.plt.pause(0.001)

    def is_open(self):
        return self.plt.fignum_exists(self.fig.number)


class TdoaLog:
    """프레임별 신호처리 결과를 CSV 한 파일에 이어서 기록한다."""

    def __init__(self, path, channel_count):
        self.stream = open(path, 'w', encoding='utf-8')
        columns = (['frame_id', 'reliable']
                   + [f's{i}_tdoa_us' for i in range(2, channel_count + 1)]
                   + [f's{i}_peak_ms' for i in range(1, channel_count + 1)]
                   + [f's{i}_snr' for i in range(1, channel_count + 1)])
        self.stream.write(','.join(columns) + '\n')

    def write(self, frame_id, analysis):
        values = ([str(frame_id), str(int(analysis.reliable))]
                  + [f'{v * 1e6:.4f}' for v in analysis.tdoa_s]
                  + [f'{v * 1e3:.6f}' for v in analysis.peak_times_s]
                  + [f'{v:.1f}' for v in analysis.snr])
        self.stream.write(','.join(values) + '\n')
        self.stream.flush()

    def close(self):
        self.stream.close()


def print_tdoa_summary(tdoas, total):
    """신뢰할 수 있는 프레임들의 TDOA 평균과 표준편차."""
    if not tdoas:
        print(f'TDOA: 신뢰할 수 있는 프레임 없음 (전체 {total})')
        return
    values = np.asarray(tdoas) * 1e6
    print(f'TDOA (s1 기준, 신뢰 프레임 {len(values)}/{total}):')
    for i, (mean, std) in enumerate(zip(values.mean(0), values.std(0)), 2):
        print(f'  s{i}: {mean:+8.3f} us  (표준편차 {std:.3f} us, '
              f'거리차 {mean * SOUND_SPEED * 1e-3:+.2f} mm)')


def add_processing_args(parser):
    parser.add_argument('--low-hz', type=float, default=LOW_HZ, help='대역통과 하한 [Hz]')
    parser.add_argument('--high-hz', type=float, default=HIGH_HZ, help='대역통과 상한 [Hz]')
    parser.add_argument('--search-range-ms', nargs=2, type=float, metavar=('START', 'END'),
                        help='피크 탐색/교차상관에 쓸 시간 구간 [ms] (트리거 잡음 제외용)')
    parser.add_argument('--raw', action='store_true',
                        help='그래프에 신호처리 결과 대신 원본 ADC 값 표시')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', help='시리얼 포트 (기본: Due Native USB 자동 검색)')
    parser.add_argument('--frames', type=int, default=10,
                        help='저장할 프레임 수, 0 이면 Ctrl+C 까지 계속 (기본: 10)')
    parser.add_argument('--out', type=Path,
                        help='저장 폴더 (기본: real_signal/due_capture/<시각>)')
    parser.add_argument('--no-save', action='store_true', help='CSV 를 저장하지 않음')
    parser.add_argument('--live', action='store_true', help='수신 파형을 실시간 그래프로 표시')
    parser.add_argument('--zoom', nargs=2, type=float, metavar=('START', 'END'),
                        help='--live 그래프의 시간 구간 [ms]')
    parser.add_argument('--timeout', type=float, default=1.0, help='시리얼 읽기 타임아웃 [s]')
    add_processing_args(parser)
    args = parser.parse_args()
    if args.frames < 0:
        parser.error('--frames 는 0 이상이어야 합니다')

    try:
        import serial
    except ImportError:
        raise SystemExit('pyserial 이 필요합니다: pip install pyserial')

    out_dir = None
    if not args.no_save:
        out_dir = args.out or ROOT / 'real_signal' / 'due_capture' / datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir.mkdir(parents=True, exist_ok=True)

    port = args.port or find_due_port()
    # 주의: Due Native USB 를 1200 baud 로 열면 플래시가 지워진다. 1200 은 쓰지 말 것.
    # Native USB 는 baudrate 와 무관하게 전속력으로 동작한다.
    with serial.Serial(port, baudrate=115200, timeout=args.timeout) as ser:
        ser.dtr = True  # 펌웨어는 DTR/RTS 가 켜져야 전송을 시작한다
        ser.reset_input_buffer()
        print(f'{port} 수신 시작' + (f', 저장 폴더: {out_dir}' if out_dir else ''))

        plot = log = None
        tdoas = []
        saved = errors = lost = 0
        any_clipped = False
        last_id = None
        started = time.monotonic()
        try:
            while args.frames == 0 or saved < args.frames:
                try:
                    frame, skipped = read_frame(ser)
                except TimeoutError:
                    print('데이터 없음: 보드 전원/포트/펌웨어를 확인하세요')
                    continue
                except FrameError as exc:
                    errors += 1
                    print(f'프레임 오류 (재동기화): {exc}')
                    continue

                if skipped and last_id is not None:
                    print(f'  동기화 중 {skipped} 바이트 건너뜀')
                if last_id is not None and frame.frame_id != last_id + 1:
                    gap = (frame.frame_id - last_id - 1) & 0xFFFFFFFF
                    lost += gap
                    print(f'  frame_id {last_id} -> {frame.frame_id}: {gap}개 누락')
                last_id = frame.frame_id

                p2p = np.ptp(frame.samples, axis=1)
                clipped = ((frame.samples == 0) | (frame.samples == ADC_MASK)).any(axis=1)
                any_clipped |= bool(clipped.any())
                info = '  '.join(f's{i}:{v:4d}{"!" if c else " "}'
                                 for i, (v, c) in enumerate(zip(p2p, clipped), 1))
                print(f'frame {frame.frame_id:6d}  p-p {info}')

                try:
                    analysis = analyze_frame(frame.samples, args.low_hz, args.high_hz,
                                             args.search_range_ms)
                except ValueError as exc:
                    analysis = None
                    print(f'  신호처리 실패: {exc}')
                else:
                    print(f'  TDOA {format_tdoa(analysis)}')
                    if analysis.reliable:
                        tdoas.append(analysis.tdoa_s)

                if out_dir:
                    save_csv(frame, out_dir / f'frame_{frame.frame_id:06d}.csv')
                    if analysis is not None:
                        if log is None:
                            log = TdoaLog(out_dir / 'tdoa.csv', len(frame.samples))
                        log.write(frame.frame_id, analysis)
                saved += 1

                if args.live:
                    if plot is None:
                        plot = ChannelPlot(len(frame.samples))
                    elif not plot.is_open():
                        break
                    plot.update(frame.channel_time_s(), frame.samples,
                                f'frame {frame.frame_id}', args.zoom,
                                None if args.raw else analysis)
                    plot.pause()
        except KeyboardInterrupt:
            print()
        finally:
            if log is not None:
                log.close()

    elapsed = time.monotonic() - started
    print(f'수신 {saved}프레임 / {elapsed:.1f}s, 누락 {lost}, 오류 {errors}')
    print_tdoa_summary(tdoas, saved)
    if any_clipped:
        print("'!' 표시 채널은 0 또는 4095 에 닿음 (클리핑)")


if __name__ == '__main__':
    sys.exit(main())
