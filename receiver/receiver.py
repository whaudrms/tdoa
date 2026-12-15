"""Arduino Due 4채널 TDOA 프레임 수신기 (arduino.c 펌웨어용).

Native USB 포트에서 프레임을 받아 프레임마다 CSV 한 개로 저장합니다.
CSV 에는 보드가 보낸 모든 채널을 핀 이름으로 저장한다: time_s, A7_amplitude, A6_amplitude, ...

채널 선택 (Due 는 핀 번호와 ADC 채널 번호가 반대, A7 = CH0 ... A0 = CH7):
    보드는 arduino.c 가 켠 채널을 모두 보내고, 샘플 태그로 채널 번호를 알린다.
    configs/receiver.yaml 의 sensors.sK.pin 에 적힌 핀의 채널만 골라 TDOA/위치 추정에 쓴다.
    예: 보드가 A7, A6, A5, A4 를 보내도 pin 이 A7, A6, A4 면 그 3개만 쓴다.

프레임 형식 (little-endian):
    "TDOA" | frame_id u32 | sample_count u16 | channel_count u8 | flags u8 |
    payload_bytes u32 | payload: u16 x (sample_count * channel_count), 채널 교대 저장
    각 u16 의 상위 4bit 는 채널 번호 태그, 하위 12bit 는 ADC 값.

실제 샘플 시각: ADC 하나가 트리거마다 켜진 채널을 번호 순서로 차례로 변환하므로
    보드가 보낸 k 번째 채널(slot k)의 n 번째 샘플 시각 = n / 200kHz + k * CHANNEL_STEP_S
CSV 의 time_s 는 첫 채널 기준 시각이다.

신호처리 (프레임마다, analyze_frame):
    DC 제거 -> 필터(기본 30~50kHz 4차 zero-phase 대역통과) -> Hilbert 포락선 -> 기준 센서(config reference, 기본 s1) 대비 포락선 교차상관 TDOA
    필터 종류/차수/방식은 config 의 signal.filter_type / filter_order / filter_phase 또는 --filter-* 옵션.
    (signal_process.tdoa_signal_processing.process_measurement 재사용)
    여기에 채널 간 샘플 시각 차이(slot * CHANNEL_STEP_S)를 더해 실제 시각 기준으로 보정한다.
    모든 채널의 SNR 이 충분하면 위치까지 추정한다 (왕복이면 TDOA / 2).
    저장 시 프레임별 결과를 tdoa.csv 에 함께 기록한다.

설정: configs/receiver.yaml (포트, 프레임 수, 필터 대역/종류/차수/방식, solver, 전파 방식, 센서 좌표).
명령행 옵션을 주면 config 값보다 우선한다. 다른 설정 파일은 --config 로 지정.
"""

import argparse
import struct
import sys
import time
from dataclasses import dataclass, replace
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
MAX_PAYLOAD = 1 << 20  # 헤더가 깨졌을 때 거대한 read 를 막는 상한

DUE_VID = 0x2341
DUE_NATIVE_PID = 0x003E  # Programming port 는 0x003D
SAMBA_VID, SAMBA_PID = 0x03EB, 0x6124  # 펌웨어가 지워진 SAM3X 부트로더 (Atmel SAM-BA)

ROOT = Path(__file__).resolve().parent.parent  # 프로젝트 루트
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.loader import (RECEIVER_CONFIG, PROPAGATIONS, DUE_CHANNEL_PINS,  # noqa: E402
                            ADC_PINS, PIN_CHANNELS, ConfigError, check_solver_sensors, load_receiver_config, override, position_error,
                            sensor_index, check_filter, FILTER_TYPES, FILTER_PHASES,
                            DEFAULT_FILTER_TYPE, DEFAULT_FILTER_ORDER, DEFAULT_FILTER_PHASE)


# analyze_frame 의 기본값. 실행 시에는 configs/receiver.yaml 의 signal 값을 쓴다.
LOW_HZ, HIGH_HZ = 30_000.0, 50_000.0
MIN_SNR = 5.0  # 포락선 피크 / 포락선 중앙값. 이보다 낮은 채널의 TDOA 는 신뢰하지 않음


class FrameError(Exception):
    """프레임 헤더/페이로드가 형식에 맞지 않음. 다음 MAGIC 에서 다시 동기화한다."""


@dataclass
class Frame:
    frame_id: int
    flags: int
    samples: np.ndarray  # shape (channel_count, sample_count), 12bit ADC 값
    pins: tuple = DUE_CHANNEL_PINS  # 각 행의 Due 핀 (샘플 태그에서), 보드가 보낸 순서

    @property
    def time_s(self):
        """CH0 기준 샘플 시각, shape (sample_count,)."""
        return np.arange(self.samples.shape[1]) / SAMPLE_RATE_HZ

    def channel_time_s(self, step_s=CHANNEL_STEP_S):
        """채널별 실제 샘플 시각, shape (channel_count, sample_count)."""
        return channel_times(*self.samples.shape, step_s)


def channel_times(channel_count, sample_count, step_s=CHANNEL_STEP_S, slots=None):
    """slots: 각 행이 보드 변환 순서에서 몇 번째인지 (기본 0, 1, 2, ...)."""
    base = np.arange(sample_count) / SAMPLE_RATE_HZ
    slots = np.arange(channel_count) if slots is None else np.asarray(slots)
    return base[None, :] + step_s * slots[:, None]


def select_channels(samples, pins, cfg):
    """보드가 보낸 채널(pins 순서) 중 cfg 센서 핀의 채널만 s1.. 순서로 고른다.

    (samples, slots) 를 돌려준다. slots 는 고른 채널의 보드 변환 순서 (샘플 시각 보정용).
    """
    pins = list(pins)
    missing = [f'{name}={pin}' for name, pin in zip(cfg.sensor_names, cfg.sensor_pins)
               if pin not in pins]
    if missing:
        raise ConfigError(f'{cfg.path}: {", ".join(missing)} 는 보드가 보내지 않는 핀입니다 '
                          f'(보드: {", ".join(pins)}). 배선/pin 을 확인하거나 '
                          'arduino.c 에서 그 채널을 켜세요')
    slots = [pins.index(pin) for pin in cfg.sensor_pins]
    return samples[slots], slots


@dataclass
class Analysis:
    filtered: np.ndarray      # (channel, sample) 필터 통과 신호
    envelope: np.ndarray      # (channel, sample) Hilbert 포락선
    peak_times_s: np.ndarray  # (channel,) 포락선 피크의 실제 시각 (채널 보정 포함)
    tdoa_s: np.ndarray        # (channel - 1,) 기준 채널 대비 도달 시간차 (others 순서), 양수면 늦게 도착
    snr: np.ndarray           # (channel,) 포락선 피크 / 포락선 중앙값
    min_snr: float = MIN_SNR
    reference: int = 0        # 기준 채널

    @property
    def reliable(self):
        return bool((self.snr >= self.min_snr).all())

    @property
    def others(self):
        """tdoa_s 의 각 값이 속한 채널 (기준 제외, 채널 순서)."""
        return [k for k in range(len(self.snr)) if k != self.reference]

    def channel_tdoa(self, channel):
        """채널 하나의 TDOA, 기준 채널이면 None."""
        return None if channel == self.reference else self.tdoa_s[self.others.index(channel)]


def analyze_frame(samples, low_hz=LOW_HZ, high_hz=HIGH_HZ, search_range_ms=None,
                  step_s=CHANNEL_STEP_S, min_snr=MIN_SNR, reference=0, slots=None, *,
                  filter_type=DEFAULT_FILTER_TYPE, filter_order=DEFAULT_FILTER_ORDER,
                  filter_phase=DEFAULT_FILTER_PHASE):
    """한 프레임 (channel, sample) 을 신호처리해 채널 보정된 TDOA 를 구한다.

    TDOA 는 reference 채널 대비이며 나머지 채널 순서로 나온다 (Analysis.others).
    slots: 각 행의 보드 변환 순서 (select_channels), 기본은 0, 1, 2, ...
    filter_*: SignalConfig.filter_options (기본 bandpass 4차 zero-phase).
    """
    from signal_process.tdoa_signal_processing import process_measurement

    channel_count, sample_count = samples.shape
    base_time = np.arange(sample_count) / SAMPLE_RATE_HZ
    result = process_measurement(base_time, samples, low_hz, high_hz, search_range_ms, reference,
                                 filter_type=filter_type, filter_order=filter_order,
                                 filter_phase=filter_phase)
    # slot k 채널의 샘플 n 은 실제로 n/fs + k*step 에 측정됐다. 같은 샘플 번호로 맞춘
    # 상관 결과에 이 차이를 더해야 실제 도달 시간차가 된다.
    offsets = step_s * (np.arange(channel_count) if slots is None else np.asarray(slots))
    envelope = result['envelope']
    peak_values = envelope[np.arange(channel_count), result['peaks']]
    noise = np.median(envelope, axis=1)
    snr = peak_values / np.maximum(noise, np.finfo(float).eps)
    others = [k for k in range(channel_count) if k != reference]
    return Analysis(result['filtered'], envelope, result['peak_times'] + offsets,
                    result['tdoa'] + offsets[others] - offsets[reference], snr, min_snr,
                    reference)


def format_tdoa(analysis, localization, names=None):
    """측정 TDOA 와 거리차 (왕복이면 TDOA/2 기준 거리차)."""
    names = names or [f's{k + 1}' for k in range(len(analysis.snr))]
    distances = localization.range_tdoa(analysis.tdoa_s) * localization.sound_speed
    parts = [f'{names[k]}: {t * 1e6:+7.2f}us ({d * 1e3:+6.1f}mm)'
             for k, t, d in zip(analysis.others, analysis.tdoa_s, distances)]
    flag = '' if analysis.reliable else f'  [SNR<{analysis.min_snr:g}: 신뢰 낮음]'
    return '  '.join(parts) + flag


def process_frame(samples, cfg, step_s=CHANNEL_STEP_S, slots=None):
    """신호처리 + 위치 추정 후 결과를 출력한다. (analysis, position), 실패한 단계는 None.

    samples 는 select_channels 로 고른 cfg 센서 순서의 채널, slots 는 그 변환 순서.
    """
    if len(samples) != len(cfg.sensors):
        raise SystemExit(f'프레임 채널 {len(samples)}개, {cfg.path} 의 센서 {len(cfg.sensors)}개: '
                         '개수가 같아야 합니다')
    signal = cfg.signal
    try:
        analysis = analyze_frame(samples, signal.low_hz, signal.high_hz, signal.search_range_ms,
                                 step_s, signal.min_snr, cfg.reference, slots,
                                 **signal.filter_options)
    except ValueError as exc:
        print(f'  신호처리 실패: {exc}')
        return None, None
    print(f'  TDOA {format_tdoa(analysis, cfg.localization, cfg.sensor_names)}')
    if not analysis.reliable:
        return analysis, None
    try:
        position, _ = cfg.localization.estimate(cfg.ordered_sensors, analysis.tdoa_s)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        print(f'  위치 추정 실패 ({cfg.localization.solver}): {exc}')
        return analysis, None
    error = position_error(position, cfg.true_position)
    print(f'  위치 x={position[0]:+.4f} m  y={position[1]:+.4f} m'
          + ('' if error is None else f'  (실제 위치와 오차 {error * 1e3:.1f} mm)'))
    return analysis, position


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
    """(samples, pins). pins 는 샘플 태그에서 읽은 각 채널의 Due 핀."""
    raw = np.frombuffer(data, dtype='<u2').reshape(sample_count, channel_count)
    tags = raw >> 12
    channels = tags[0]
    if len(set(channels.tolist())) != channel_count or any(int(c) not in ADC_PINS for c in channels):
        raise FrameError(f'채널 태그 이상: 샘플 0 의 태그 {channels.tolist()}')
    bad = np.flatnonzero((tags != channels).any(axis=1))
    if bad.size:
        row = bad[0]
        raise FrameError(f'채널 태그 불일치: 샘플 {row} 의 태그 {tags[row].tolist()}, '
                         f'샘플 0 은 {channels.tolist()} (총 {bad.size}개 샘플)')
    return (raw & ADC_MASK).T.copy(), tuple(ADC_PINS[int(c)] for c in channels)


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
    samples, pins = decode_payload(read_exact(stream, payload_bytes), sample_count, channel_count)
    return Frame(frame_id, flags, samples, pins), skipped


def save_csv(frame, path):
    columns = ['time_s'] + [f'{pin}_amplitude' for pin in frame.pins]
    table = np.column_stack([frame.time_s, frame.samples.T])
    np.savetxt(path, table, delimiter=',', header=','.join(columns), comments='',
               fmt=['%.6f'] + ['%d'] * len(frame.samples))


def load_frame_csv(path):
    """(samples, pins). 열 이름 A7_amplitude 처럼 핀이 적힌 CSV, 또는 예전 형식
    s1_amplitude.. (펌웨어 기본 배선 A7, A6, A5, A4 로 본다)."""
    with open(path, encoding='utf-8') as stream:
        columns = stream.readline().strip().split(',')
    picked = [i for i, name in enumerate(columns) if name.endswith('_amplitude')]
    if 'time_s' not in columns or not picked:
        raise ValueError(f'{path}: time_s, A7_amplitude ... 열이 필요합니다')
    names = [columns[i][:-len('_amplitude')] for i in picked]
    if all(name in PIN_CHANNELS for name in names):
        pins = tuple(names)
    elif names == [f's{k}' for k in range(1, len(names) + 1)] and len(names) <= len(DUE_CHANNEL_PINS):
        pins = DUE_CHANNEL_PINS[:len(names)]
    else:
        raise ValueError(f'{path}: 알 수 없는 채널 열 {names}')
    return np.loadtxt(path, delimiter=',', skiprows=1, usecols=picked).T, pins


def find_due_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for port in ports:
        if port.vid == DUE_VID and port.pid == DUE_NATIVE_PID:
            return port.device
    for port in ports:
        if port.vid == SAMBA_VID and port.pid == SAMBA_PID:
            raise SystemExit(f'{port.device} 는 SAM-BA 부트로더 상태입니다 (03eb:6124, 펌웨어가 지워짐).\n'
                             'receiver/arduino.c 를 다시 업로드하세요 '
                             '(Arduino IDE 보드: Arduino Due (Native USB Port), 포트: '
                             f'{port.device}). 업로드 후 2341:003e 로 다시 잡힙니다.')
    found = ', '.join(f'{p.device} ({p.description})' for p in ports) or '없음'
    raise SystemExit(f'Arduino Due Native USB 포트를 찾지 못했습니다. 연결된 포트: {found}\n'
                     '--port 로 직접 지정하세요. (Programming Port 가 아니라 Native USB 에 연결)')


def raw_labels(pins, cfg):
    """원본 창 축 이름: 보드의 모든 채널, 사용하는 핀은 센서 이름을 붙인다."""
    used = dict(zip(cfg.sensor_pins, cfg.sensor_names))
    return [f'{pin} = {used[pin]}' if pin in used else f'{pin} (unused)' for pin in pins]


class RawPlot:
    """신호처리 전 원본 ADC 값을 보드가 보낸 모든 채널에 대해 그리는 별도 창."""

    def __init__(self, pins, cfg, interactive=True):
        self.pins = tuple(pins)
        self.plot = ChannelPlot(len(pins), interactive, raw_labels(pins, cfg), 'raw ADC')
        self.fig, self.plt = self.plot.fig, self.plot.plt

    def update(self, samples, pins, title='', xlim_ms=None, step_s=CHANNEL_STEP_S):
        if tuple(pins) != self.pins:
            raise ValueError(f'채널 구성이 바뀜: {self.pins} -> {tuple(pins)}')
        self.plot.update(channel_times(*samples.shape, step_s), samples,
                         f'{title}   raw ADC (before processing)', xlim_ms)

    def is_open(self):
        return self.plot.is_open()


def channel_labels(cfg):
    """채널 그래프 축 이름: 's1 (CH0, A7)'."""
    return [f'{name} (CH{ch}, {pin})'
            for name, ch, pin in zip(cfg.sensor_names, cfg.adc_channels, cfg.sensor_pins)]


class ChannelPlot:
    """채널마다 subplot 하나씩, 각 채널의 실제 샘플 시각으로 그린다.

    analysis 를 넘기면 필터 통과 신호 + 포락선 + 피크 시각을, 없으면 원본 ADC 값을 그린다.
    """

    def __init__(self, channel_count, interactive=True, labels=None, window_title=None):
        import matplotlib.pyplot as plt
        self.plt = plt
        if interactive:
            plt.ion()
        self.fig, axes = plt.subplots(channel_count, 1, sharex=True, figsize=(11, 8),
                                      constrained_layout=True)
        if window_title and self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title(window_title)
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
            ax.set_ylabel(labels[i] if labels else f's{i + 1}')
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
                tdoa = analysis.channel_tdoa(k)
                note += '   reference' if tdoa is None else f'   TDOA {tdoa * 1e6:+.2f} us'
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

    def __init__(self, path, channel_count, true_position=None, reference=0):
        self.true_position = true_position
        self.stream = open(path, 'w', encoding='utf-8')
        # sK_tdoa_us: 기준 센서 대비 sK 의 도착 시간차 (기준 센서 열은 없다)
        columns = (['frame_id', 'reliable']
                   + [f's{k + 1}_tdoa_us' for k in range(channel_count) if k != reference]
                   + [f's{i}_peak_ms' for i in range(1, channel_count + 1)]
                   + [f's{i}_snr' for i in range(1, channel_count + 1)]
                   + ['x_m', 'y_m', 'error_mm'])
        self.stream.write(','.join(columns) + '\n')

    def write(self, frame_id, analysis, position=None):
        values = ([str(frame_id), str(int(analysis.reliable))]
                  + [f'{v * 1e6:.4f}' for v in analysis.tdoa_s]
                  + [f'{v * 1e3:.6f}' for v in analysis.peak_times_s]
                  + [f'{v:.1f}' for v in analysis.snr]
                  + (['', ''] if position is None else [f'{v:.6f}' for v in position])
                  + [_blank(position_error(position, self.true_position), 1e3, '.3f')])
        self.stream.write(','.join(values) + '\n')
        self.stream.flush()

    def close(self):
        self.stream.close()


def _blank(value, scale, fmt):
    return '' if value is None else format(value * scale, fmt)


class Summary:
    """프레임별 결과를 모아 신뢰 프레임의 TDOA / 위치 평균과 표준편차를 출력한다."""

    def __init__(self):
        self.total = 0
        self.tdoas, self.positions = [], []

    def add(self, analysis, position):
        self.total += 1
        if analysis is not None and analysis.reliable:
            self.tdoas.append(analysis.tdoa_s)
        if position is not None:
            self.positions.append(position)

    def print(self, cfg):
        localization, true_position = cfg.localization, cfg.true_position
        if not self.tdoas:
            print(f'TDOA: 신뢰할 수 있는 프레임 없음 (전체 {self.total})')
            return
        tdoas = np.asarray(self.tdoas)
        distances = localization.range_tdoa(tdoas) * localization.sound_speed * 1e3
        names = [cfg.sensor_names[k] for k in cfg.order]
        print(f'TDOA ({names[0]} 기준, 신뢰 프레임 {len(tdoas)}/{self.total}, '
              f'{localization.propagation}):')
        for name, mean, std, dist in zip(names[1:], tdoas.mean(0) * 1e6, tdoas.std(0) * 1e6,
                                         distances.mean(0)):
            print(f'  {name}: {mean:+8.3f} us  (표준편차 {std:.3f} us, 거리차 {dist:+.2f} mm)')
        if not self.positions:
            print('위치: 추정된 프레임 없음')
            return
        positions = np.asarray(self.positions)
        mean, std = positions.mean(0), positions.std(0)
        median = np.median(positions, axis=0)
        print(f'위치 ({localization.solver}, {len(positions)}프레임): '
              f'x={mean[0]:+.4f} m (표준편차 {std[0] * 1e3:.2f} mm)  '
              f'y={mean[1]:+.4f} m (표준편차 {std[1] * 1e3:.2f} mm)')
        print(f'  중앙값 x={median[0]:+.4f} m  y={median[1]:+.4f} m')
        if true_position is not None:
            errors = np.linalg.norm(positions - true_position, axis=1) * 1e3
            print(f'실제 위치 ({true_position[0]:+.4f}, {true_position[1]:+.4f}) m 와 오차: '
                  f'중앙값 {np.median(errors):.1f} mm, RMS {np.sqrt(np.mean(errors ** 2)):.1f} mm, '
                  f'최대 {errors.max():.1f} mm, 중앙값 위치 오차 '
                  f'{np.linalg.norm(median - true_position) * 1e3:.1f} mm')


def add_processing_args(parser):
    """신호처리/위치 추정 옵션. 값을 주지 않으면 --config 파일의 값을 쓴다."""
    from optimization.solvers import SOLVERS
    parser.add_argument('--config', type=Path, default=RECEIVER_CONFIG,
                        help=f'설정 파일 (기본: {RECEIVER_CONFIG.relative_to(ROOT)})')
    parser.add_argument('--low-hz', type=float, help='대역통과 하한, highpass 면 차단 주파수 [Hz]')
    parser.add_argument('--high-hz', type=float, help='대역통과 상한 [Hz] (highpass 는 쓰지 않음)')
    parser.add_argument('--filter-type', choices=FILTER_TYPES, help='필터 종류 (기본: config)')
    parser.add_argument('--filter-order', type=int, metavar='N',
                        help='Butterworth 차수, 1 이상 (기본: config)')
    parser.add_argument('--filter-phase', choices=FILTER_PHASES,
                        help='zero-phase: 앞뒤로 두 번 거름 (지연 없음), causal: 한 번만 거름 (실시간용)')
    parser.add_argument('--search-range-ms', nargs=2, type=float, metavar=('START', 'END'),
                        help='피크 탐색/교차상관에 쓸 시간 구간 [ms] (트리거 잡음 제외용)')
    parser.add_argument('--propagation', choices=PROPAGATIONS, help='전파 방식')
    parser.add_argument('--solver', choices=tuple(SOLVERS), help='위치 추정 방법')
    parser.add_argument('--reference', metavar='SENSOR',
                        help='기준 센서 이름, 예: s3 (기본: config 의 reference)')
    parser.add_argument('--true-pos', nargs=2, type=float, metavar=('X', 'Y'),
                        help='실제 음원 위치 [m], 오차 계산용 (기본: config 의 true_position). '
                             'config 의 목표 위치 여러 개 대신 이 한 점을 쓴다')
    parser.add_argument('--raw', action='store_true',
                        help='그래프에 신호처리 결과 대신 원본 ADC 값 표시')
    parser.add_argument('--raw-window', action='store_true',
                        help='신호처리 전 원본 ADC 값을 별도 창에 표시 (보드가 보낸 모든 채널)')


def position_plot(cfg, trail=30, interactive=True, view_points=None):
    """센서 평면 창: 프레임마다 TDOA 쌍곡선 + 추정 위치 (tdoa.py 의 위치 그림과 같은 방식).

    view_points: 그림 범위에 더 넣을 점들 (실제 위치를 모를 때 추정 위치 범위 등)."""
    from visualization.tdoa_visualization import PositionPlot
    # PositionPlot 은 0번 센서를 기준으로 그리므로 기준 센서를 맨 앞에 둔다.
    labels = [cfg.sensor_labels[k] for k in cfg.order]
    return PositionPlot(cfg.ordered_sensors, labels, cfg.localization.sound_speed,
                        trail=trail, interactive=interactive, true_position=cfg.true_position,
                        targets=cfg.target_positions,
                        view_points=view_points)


def update_position_plot(plot, cfg, analysis, position, title):
    """신뢰 프레임이면 쌍곡선과 위치를, 아니면 제목에 이유만 표시한다."""
    # matplotlib 기본 폰트는 한글을 못 그리므로 그림 안 문구는 영어로 쓴다.
    if analysis is None:
        plot.update(title=f'{title}   (signal processing failed)')
    elif not analysis.reliable:
        plot.update(title=f'{title}   (SNR < {analysis.min_snr:g}: not localized)')
    else:
        tdoa = cfg.localization.range_tdoa(analysis.tdoa_s)
        if position is not None:
            title += f'   x={position[0]:+.4f} m  y={position[1]:+.4f} m'
            error = position_error(position, cfg.true_position)
            if error is not None:
                title += f'   error {error * 1e3:.1f} mm'
        plot.update(tdoa, position, title)


def load_config(args, parser):
    """--config 를 읽고 명령행으로 준 신호처리/위치 추정 옵션을 덮어쓴다."""
    try:
        cfg = load_receiver_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))
    window = None if args.search_range_ms is None else tuple(args.search_range_ms)
    signal = override(cfg.signal, low_hz=args.low_hz, high_hz=args.high_hz, search_range_ms=window,
                      filter_type=args.filter_type, filter_order=args.filter_order,
                      filter_phase=args.filter_phase)
    try:
        check_filter(signal)
    except ConfigError as exc:
        parser.error(str(exc))
    localization = override(cfg.localization, propagation=args.propagation, solver=args.solver)
    try:
        check_solver_sensors(localization, len(cfg.sensors), cfg.path)
    except ConfigError as exc:
        parser.error(str(exc))
    if args.reference is not None:
        try:
            cfg = override(cfg, reference=sensor_index(cfg.sensor_names, args.reference))
        except ConfigError as exc:
            parser.error(str(exc))
    if args.true_pos is not None:
        if not np.isfinite(args.true_pos).all():
            parser.error('--true-pos 는 유한한 좌표여야 합니다')
        cfg = replace(cfg, true_position=np.array(args.true_pos, dtype=float),
                      target_positions=None)
    return override(cfg, signal=signal, localization=localization)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', help='시리얼 포트 (기본: config, 없으면 Due Native USB 자동 검색)')
    parser.add_argument('--frames', type=int,
                        help='저장할 프레임 수, 0 이면 Ctrl+C 까지 계속 (기본: config)')
    parser.add_argument('--out', type=Path,
                        help='저장 폴더 (기본: config 의 capture.out_root/<시각>)')
    parser.add_argument('--no-save', action='store_true', help='CSV 를 저장하지 않음')
    parser.add_argument('--live', action='store_true', help='수신 파형을 실시간 그래프로 표시')
    parser.add_argument('--zoom', nargs=2, type=float, metavar=('START', 'END'),
                        help='--live 그래프의 시간 구간 [ms]')
    parser.add_argument('--plane', action='store_true',
                        help='센서 평면에 TDOA 쌍곡선과 추정 위치를 실시간 표시')
    parser.add_argument('--trail', type=int, default=30,
                        help='--plane 에 함께 표시할 이전 위치 개수 (기본: 30)')
    parser.add_argument('--timeout', type=float, help='시리얼 읽기 타임아웃 [s] (기본: config)')
    add_processing_args(parser)
    args = parser.parse_args()
    if args.frames is not None and args.frames < 0:
        parser.error('--frames 는 0 이상이어야 합니다')
    if args.trail < 0:
        parser.error('--trail 은 0 이상이어야 합니다')
    cfg = load_config(args, parser)
    cfg = override(cfg, port=args.port, frames=args.frames, timeout_s=args.timeout,
                   save=False if args.no_save else None)

    try:
        import serial
    except ImportError:
        raise SystemExit('pyserial 이 필요합니다: pip install pyserial')

    out_dir = None
    if cfg.save:
        out_dir = args.out or cfg.out_root / datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir.mkdir(parents=True, exist_ok=True)

    loc = cfg.localization
    print(f'설정: {cfg.path}  ({loc.propagation}, solver={loc.solver}, {cfg.signal.filter_label})')
    print('센서: ' + '  '.join(f'{label} ({x:.2f}, {y:.2f}) m'
                             for label, (x, y) in zip(cfg.sensor_labels, cfg.sensors))
          + f'   기준: {cfg.sensor_names[cfg.reference]}')
    if cfg.target_positions is not None:
        print(f'목표 위치 {len(cfg.target_positions)}개: --plane 에 초록 별로 표시만 하고 오차는 계산하지 않음')
    port = cfg.port or find_due_port()
    # 주의: Due Native USB 를 1200 baud 로 열면 플래시가 지워진다. 1200 은 쓰지 말 것.
    # Native USB 는 baudrate 와 무관하게 전속력으로 동작한다.
    with serial.Serial(port, baudrate=115200, timeout=cfg.timeout_s) as ser:
        ser.dtr = True  # 펌웨어는 DTR/RTS 가 켜져야 전송을 시작한다
        ser.reset_input_buffer()
        print(f'{port} 수신 시작' + (f', 저장 폴더: {out_dir}' if out_dir else ''))

        plot = plane = raw_plot = log = None
        summary = Summary()
        saved = errors = lost = 0
        any_clipped = False
        last_id = None
        started = time.monotonic()
        try:
            while cfg.frames == 0 or saved < cfg.frames:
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

                try:
                    samples, slots = select_channels(frame.samples, frame.pins, cfg)
                except ConfigError as exc:
                    raise SystemExit(str(exc))
                # p-p 는 보드가 보낸 모든 채널, 사용하는 핀은 센서 이름을 붙인다 (A4=s3)
                used = dict(zip(cfg.sensor_pins, cfg.sensor_names))
                p2p = np.ptp(frame.samples, axis=1)
                clipped = ((frame.samples == 0) | (frame.samples == ADC_MASK)).any(axis=1)
                any_clipped |= bool(clipped[slots].any())
                info = '  '.join(f'{pin}{"=" + used[pin] if pin in used else ""}:'
                                 f'{v:4d}{"!" if c else " "}'
                                 for pin, v, c in zip(frame.pins, p2p, clipped))
                print(f'frame {frame.frame_id:6d}  p-p {info}')

                analysis, position = process_frame(samples, cfg, slots=slots)
                summary.add(analysis, position)

                if out_dir:
                    save_csv(frame, out_dir / f'frame_{frame.frame_id:06d}.csv')
                    if analysis is not None:
                        if log is None:
                            log = TdoaLog(out_dir / 'tdoa.csv', len(samples),
                                          cfg.true_position, cfg.reference)
                        log.write(frame.frame_id, analysis, position)
                saved += 1

                if args.live:
                    if plot is None:
                        plot = ChannelPlot(len(samples), labels=channel_labels(cfg))
                    elif not plot.is_open():
                        break
                    title = f'frame {frame.frame_id}'
                    if position is not None:
                        title += f'   x={position[0]:+.4f} m  y={position[1]:+.4f} m'
                    plot.update(channel_times(*samples.shape, slots=slots), samples, title,
                                args.zoom,
                                None if args.raw else analysis)
                if args.raw_window:
                    if raw_plot is None:
                        raw_plot = RawPlot(frame.pins, cfg)
                    elif not raw_plot.is_open():
                        break
                    raw_plot.update(frame.samples, frame.pins, f'frame {frame.frame_id}',
                                    args.zoom)
                if args.plane:
                    if plane is None:
                        plane = position_plot(cfg, args.trail)
                    elif not plane.is_open():
                        break
                    update_position_plot(plane, cfg, analysis, position, f'frame {frame.frame_id}')
                if args.live or args.plane or args.raw_window:
                    (plot or plane or raw_plot).plt.pause(0.001)
        except KeyboardInterrupt:
            print()
        finally:
            if log is not None:
                log.close()

    elapsed = time.monotonic() - started
    print(f'수신 {saved}프레임 / {elapsed:.1f}s, 누락 {lost}, 오류 {errors}')
    summary.print(cfg)
    if any_clipped:
        print("'!' 표시 채널은 0 또는 4095 에 닿음 (클리핑)")


if __name__ == '__main__':
    sys.exit(main())
