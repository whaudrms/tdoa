"""configs/*.yaml 읽기와 검증.

    configs/offline.yaml   오프라인 분석 (real_signal/real_sample_* 데이터)
    configs/receiver.yaml  실시간 수신 (Arduino Due -> real_signal/due_capture)

경로 값은 프로젝트 루트 기준으로 해석한다.
"""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / 'configs'
OFFLINE_CONFIG = CONFIG_DIR / 'offline.yaml'
RECEIVER_CONFIG = CONFIG_DIR / 'receiver.yaml'

PROPAGATIONS = ('one-way', 'round-trip')

# 신호처리 필터. bandpass 는 low_hz~high_hz, highpass 는 low_hz 이상을 통과시킨다.
# zero-phase: 앞뒤로 두 번 거르는 sosfiltfilt (지연 0, 오프라인 전용, 감쇠 기울기 2배).
# causal: 한 번만 거르는 sosfilt (실시간 가능, 군지연이 생기지만 모든 채널에 같아 TDOA 에서 상쇄).
FILTER_TYPES = ('bandpass', 'highpass')
FILTER_PHASES = ('zero-phase', 'causal')
DEFAULT_FILTER_TYPE, DEFAULT_FILTER_ORDER, DEFAULT_FILTER_PHASE = 'bandpass', 4, 'zero-phase'

# SAM3X ADC 채널 번호 -> Arduino Due 보드 핀 (핀 번호와 채널 번호가 반대: A7 = CH0 ... A0 = CH7)
ADC_PINS = {0: 'A7', 1: 'A6', 2: 'A5', 3: 'A4', 4: 'A3', 5: 'A2', 6: 'A1', 7: 'A0',
            10: 'A8', 11: 'A9', 12: 'A10', 13: 'A11', 14: 'D52', 15: '온도센서'}

PIN_CHANNELS = {pin: ch for ch, pin in ADC_PINS.items() if ch != 15}

# 보드는 펌웨어(arduino.c)가 켠 채널을 모두 보내고, 샘플 태그로 각 채널의 번호를 알린다.
# 수신기는 configs/receiver.yaml 의 sensors.sK.pin 에 해당하는 채널만 골라 TDOA 에 쓴다.
# 펌웨어 기본 배선 (pin 을 생략한 센서와, 핀 정보가 없는 예전 CSV 에 쓴다).
DUE_CHANNEL_PINS = ('A7', 'A6', 'A5', 'A4')
DUE_ADC_CHANNELS = tuple(PIN_CHANNELS[pin] for pin in DUE_CHANNEL_PINS)  # 0, 1, 2, 3


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SignalConfig:
    low_hz: float
    high_hz: float
    search_range_ms: tuple = None
    min_snr: float = None
    filter_type: str = DEFAULT_FILTER_TYPE
    filter_order: int = DEFAULT_FILTER_ORDER
    filter_phase: str = DEFAULT_FILTER_PHASE

    @property
    def filter_options(self):
        """process_measurement / analyze_frame 에 넘길 필터 인자."""
        return dict(filter_type=self.filter_type, filter_order=self.filter_order,
                    filter_phase=self.filter_phase)

    @property
    def filter_label(self):
        """출력용 요약, 예: 'bandpass 30~50 kHz, 4차 zero-phase'."""
        band = (f'{self.low_hz / 1e3:g}~{self.high_hz / 1e3:g} kHz'
                if self.filter_type == 'bandpass' else f'{self.low_hz / 1e3:g} kHz 이상')
        return f'{self.filter_type} {band}, {self.filter_order}차 {self.filter_phase}'


@dataclass(frozen=True)
class LocalizationConfig:
    propagation: str
    sound_speed: float
    solver: str
    ocp: str
    lm_lambda: float

    @property
    def round_trip(self):
        return self.propagation == 'round-trip'

    def range_tdoa(self, tdoa_s):
        """측정 TDOA -> 위치 추정용 TDOA (왕복이면 절반)."""
        return np.asarray(tdoa_s, dtype=float) / (2.0 if self.round_trip else 1.0)

    def estimate(self, sensors, tdoa_s):
        """측정 TDOA 로 위치를 구한다. (position, r0) 를 돌려준다."""
        from ocp.registry import solver_options
        from optimization.solvers import SOLVERS
        options = solver_options(self.solver, self.ocp, self.lm_lambda)
        return SOLVERS[self.solver](sensors, self.range_tdoa(tdoa_s), self.sound_speed, **options)


@dataclass(frozen=True)
class OfflineConfig:
    path: Path
    sample_root: Path
    sample_rate_hz: float
    sensor_names: list
    sensor_files: list
    sensors: np.ndarray  # (n, 2) [m], rx0 이 기준
    signal: SignalConfig
    localization: LocalizationConfig
    true_position: np.ndarray = None  # (2,) [m], 오차 평가용


@dataclass(frozen=True)
class ReceiverConfig:
    path: Path
    port: str
    timeout_s: float
    frames: int
    save: bool
    out_root: Path
    sensor_names: list
    sensors: np.ndarray  # (n, 2) [m], s1 이 기준
    signal: SignalConfig
    localization: LocalizationConfig
    true_position: np.ndarray = None  # (2,) [m], 오차 평가용
    sensor_pins: tuple = DUE_CHANNEL_PINS  # s1.. 이 연결된 Due 핀
    reference: int = 0  # 기준 센서의 채널 번호 (s1 = 0)
    # (n, 2) [m]. yaml true_position 에 위치를 여러 개 적으면 여기로 온다.
    # --plane 에 초록 별로 표시만 하고 오차는 계산하지 않는다 (이때 true_position 은 None).
    target_positions: np.ndarray = None

    @property
    def adc_channels(self):
        """s1.. 의 ADC 채널 번호 = 프레임 샘플 태그 기대값."""
        return tuple(PIN_CHANNELS[pin] for pin in self.sensor_pins)

    @property
    def sensor_labels(self):
        """그래프/출력용 이름: 's1 (A7)'."""
        return [f'{name} ({pin})' for name, pin in zip(self.sensor_names, self.sensor_pins)]

    @property
    def order(self):
        """기준 센서를 맨 앞에 둔 채널 순서. TDOA 는 order[1:] 순서로 나온다."""
        return [self.reference] + [i for i in range(len(self.sensors)) if i != self.reference]

    @property
    def ordered_sensors(self):
        """solver 용 좌표: 기준 센서가 0번."""
        return self.sensors[self.order]


def override(config, **values):
    """None 이 아닌 값만 바꾼 사본 (명령행 옵션 > config)."""
    names = {f.name for f in fields(config)}
    unknown = set(values) - names
    if unknown:
        raise TypeError(f'알 수 없는 설정: {sorted(unknown)}')
    return replace(config, **{k: v for k, v in values.items() if v is not None})


def load_offline_config(path=OFFLINE_CONFIG):
    path, data = _read(path)
    data_section = _section(data, 'data', path)
    root = _path(_get(data_section, 'root', path, 'data'))
    sample_rate = _positive(_get(data_section, 'sample_rate_hz', path, 'data'), 'data.sample_rate_hz', path)

    catalog = {}
    for name, xy in _section(data, 'sensor_catalog', path).items():
        catalog[str(name)] = _xy(xy, f'sensor_catalog.{name}', path)

    selected = _get(data, 'sensors', path)
    if not isinstance(selected, list):
        raise ConfigError(f'{path}: sensors 는 {{name, sample}} 목록이어야 합니다')
    names, files, coordinates = [], [], []
    for i, entry in enumerate(selected):
        where = f'sensors[{i}]'
        if not isinstance(entry, dict):
            raise ConfigError(f'{path}: {where} 는 {{name: ..., sample: ...}} 형식이어야 합니다')
        name = str(_get(entry, 'name', path, where))
        sample = _get(entry, 'sample', path, where)
        if name not in catalog:
            raise ConfigError(f'{path}: {where}.name={name!r} 이 sensor_catalog 에 없습니다 '
                              f'(이름은 따옴표로 감쌀 것)')
        if not isinstance(sample, int) or isinstance(sample, bool) or sample < 1:
            raise ConfigError(f'{path}: {where}.sample 은 1 이상의 정수여야 합니다')
        names.append(name)
        files.append(root / name / f'{name}_sample_{sample}.csv')
        coordinates.append(catalog[name])
    _check_sensor_names(names, path)

    return OfflineConfig(path, root, sample_rate, names, files, np.array(coordinates),
                         _signal(data, path, with_snr=False), _localization(data, path),
                         _true_position(data, path))


def load_receiver_config(path=RECEIVER_CONFIG):
    path, data = _read(path)
    serial = _section(data, 'serial', path)
    capture = _section(data, 'capture', path)
    port = serial.get('port')
    frames = _get(capture, 'frames', path, 'capture')
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 0:
        raise ConfigError(f'{path}: capture.frames 는 0 이상의 정수여야 합니다')
    save = _get(capture, 'save', path, 'capture')
    if not isinstance(save, bool):
        raise ConfigError(f'{path}: capture.save 는 true 또는 false 여야 합니다')

    sensors = _section(data, 'sensors', path)
    names = [str(name) for name in sensors]
    expected = [f's{i}' for i in range(1, len(names) + 1)]
    if names != expected:
        raise ConfigError(f'{path}: sensors 키는 {expected} 순서여야 합니다 (현재 {names})')
    _check_sensor_names(names, path)
    if len(names) > len(DUE_CHANNEL_PINS):
        raise ConfigError(f'{path}: 펌웨어 채널은 {len(DUE_CHANNEL_PINS)}개 '
                          f'({", ".join(DUE_CHANNEL_PINS)}) 입니다')
    coordinates, pins = [], []
    for i, name in enumerate(names):
        xy, pin = _receiver_sensor(sensors[name], f'sensors.{name}', path)
        pin = pin or DUE_CHANNEL_PINS[i]
        if pin not in PIN_CHANNELS:
            raise ConfigError(f'{path}: sensors.{name}.pin={pin!r} 는 ADC 핀이 아닙니다 '
                              f'(가능: {", ".join(PIN_CHANNELS)})')
        coordinates.append(xy)
        pins.append(pin)
    duplicated = sorted({pin for pin in pins if pins.count(pin) > 1})
    if duplicated:
        raise ConfigError(f'{path}: 같은 핀을 여러 센서에 지정했습니다: {", ".join(duplicated)}')
    coordinates = np.array(coordinates)
    localization = _localization(data, path)
    check_solver_sensors(localization, len(names), path)
    true_position, targets = _receiver_true_position(data, path)

    return ReceiverConfig(
        path, None if port is None else str(port),
        _positive(_get(serial, 'timeout_s', path, 'serial'), 'serial.timeout_s', path),
        frames, save, _path(_get(capture, 'out_root', path, 'capture')),
        names, coordinates, _signal(data, path, with_snr=True), localization,
        true_position, tuple(pins),
        sensor_index(names, data.get('reference', names[0]), path),
        target_positions=targets)


def check_solver_sensors(localization, sensor_count, path):
    """linear_least_squares 는 센서 4개 이상 필요 (나머지 solver 는 3개면 된다)."""
    if localization.solver == 'linear_least_squares' and sensor_count < 4:
        raise ConfigError(f'{path}: 센서가 {sensor_count}개면 linear_least_squares 는 쓸 수 없습니다 '
                          '(4개 이상 필요). localization.solver 를 gauss_newton 등으로 바꾸세요')


def _read(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit('PyYAML 이 필요합니다: pip install pyyaml')
    path = Path(path)
    if not path.exists():
        raise ConfigError(f'설정 파일이 없습니다: {path}')
    with path.open(encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ConfigError(f'{path}: 최상위가 key: value 형식이어야 합니다')
    return path, data


def _get(mapping, key, path, section=None):
    if key not in mapping:
        where = f'{section}.{key}' if section else key
        raise ConfigError(f'{path}: {where} 항목이 없습니다')
    return mapping[key]


def _section(data, key, path):
    value = _get(data, key, path)
    if not isinstance(value, dict):
        raise ConfigError(f'{path}: {key} 는 key: value 묶음이어야 합니다')
    return value


def _path(value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else ROOT / path


def _number(value, where, path):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f'{path}: {where} 는 숫자여야 합니다 (현재 {value!r})') from None
    if isinstance(value, bool) or not np.isfinite(number):
        raise ConfigError(f'{path}: {where} 는 유한한 숫자여야 합니다 (현재 {value!r})')
    return number


def _positive(value, where, path):
    number = _number(value, where, path)
    if number <= 0:
        raise ConfigError(f'{path}: {where} 는 0 보다 커야 합니다')
    return number


def _xy(value, where, path):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f'{path}: {where} 는 [x, y] 여야 합니다')
    return tuple(_number(v, where, path) for v in value)


def sensor_index(names, name, path='명령행'):
    """기준 센서 이름 -> 채널 번호."""
    name = str(name)
    if name not in names:
        raise ConfigError(f'{path}: reference={name!r} 가 sensors 에 없습니다 (가능: {", ".join(names)})')
    return names.index(name)


def _receiver_sensor(value, where, path):
    """{pin: A7, xy: [x, y]} 또는 [x, y]. (xy, pin 또는 None) 을 돌려준다."""
    if isinstance(value, dict):
        unknown = set(value) - {'pin', 'xy'}
        if unknown or 'xy' not in value:
            raise ConfigError(f'{path}: {where} 는 {{pin: A7, xy: [x, y]}} 형식이어야 합니다')
        pin = value.get('pin')
        return _xy(value['xy'], f'{where}.xy', path), None if pin is None else str(pin).upper()
    return _xy(value, where, path), None


def _true_position(data, path):
    value = data.get('true_position')
    return None if value is None else np.array(_xy(value, 'true_position', path))


def _receiver_true_position(data, path):
    """receiver.yaml true_position -> (true_position, target_positions).

    [x, y] 또는 [[x, y]]: 실제 위치 하나 -> 오차 계산 + 초록 별.
    [[x1, y1], [x2, y2], ...]: 목표 여러 개 -> 초록 별 표시만, 오차 계산 안 함.
    """
    value = data.get('true_position')
    if value is None:
        return None, None
    if isinstance(value, list) and value and isinstance(value[0], list):
        points = np.array([_xy(point, f'true_position[{i}]', path)
                           for i, point in enumerate(value)])
        return (points[0], None) if len(points) == 1 else (None, points)
    return np.array(_xy(value, 'true_position', path)), None


def position_error(position, true_position):
    """추정 위치와 실제 위치의 거리 [m]. 둘 중 하나라도 없으면 None."""
    if position is None or true_position is None:
        return None
    return float(np.linalg.norm(np.asarray(position) - true_position))


def _check_sensor_names(names, path):
    if len(names) < 3 or len(set(names)) != len(names):
        raise ConfigError(f'{path}: 서로 다른 센서를 3개 이상 지정하세요')


def _signal(data, path, with_snr):
    section = _section(data, 'signal', path)
    low = _positive(_get(section, 'low_hz', path, 'signal'), 'signal.low_hz', path)
    high = _positive(_get(section, 'high_hz', path, 'signal'), 'signal.high_hz', path)
    window = section.get('search_range_ms')
    if window is not None:
        window = _xy(window, 'signal.search_range_ms', path)
        if window[0] >= window[1]:
            raise ConfigError(f'{path}: signal.search_range_ms 는 [시작, 끝] (시작 < 끝) 이어야 합니다')
    min_snr = None
    if with_snr:
        min_snr = _positive(_get(section, 'min_snr', path, 'signal'), 'signal.min_snr', path)
    # 필터 키는 생략 가능 (생략하면 기존 동작: bandpass 4차 zero-phase)
    signal = SignalConfig(low, high, window, min_snr,
                          section.get('filter_type', DEFAULT_FILTER_TYPE),
                          section.get('filter_order', DEFAULT_FILTER_ORDER),
                          section.get('filter_phase', DEFAULT_FILTER_PHASE))
    check_filter(signal, path)
    return signal


def check_filter(signal, path='명령행'):
    """필터 종류/차수/방식과 차단 주파수를 검사한다. 명령행으로 덮어쓴 값에도 쓴다."""
    if signal.filter_type not in FILTER_TYPES:
        raise ConfigError(f'{path}: signal.filter_type={signal.filter_type!r}, 가능한 값: {FILTER_TYPES}')
    if signal.filter_phase not in FILTER_PHASES:
        raise ConfigError(f'{path}: signal.filter_phase={signal.filter_phase!r}, '
                          f'가능한 값: {FILTER_PHASES}')
    order = signal.filter_order
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ConfigError(f'{path}: signal.filter_order 는 1 이상의 정수여야 합니다 (현재 {order!r})')
    # highpass 는 low_hz 만 쓰므로 high_hz 와의 대소는 따지지 않는다.
    if signal.filter_type == 'bandpass' and signal.low_hz >= signal.high_hz:
        raise ConfigError(f'{path}: bandpass 는 signal.low_hz < signal.high_hz 여야 합니다')


def _localization(data, path):
    from ocp.registry import OCP_NAMES, get_ocp
    from optimization.solvers import SOLVERS

    section = _section(data, 'localization', path)
    propagation = _get(section, 'propagation', path, 'localization')
    if propagation not in PROPAGATIONS:
        raise ConfigError(f'{path}: localization.propagation 은 {PROPAGATIONS} 중 하나여야 합니다')
    solver = _get(section, 'solver', path, 'localization')
    if solver not in SOLVERS:
        raise ConfigError(f'{path}: localization.solver={solver!r}, 가능한 값: {tuple(SOLVERS)}')
    ocp = _get(section, 'ocp', path, 'localization')
    if ocp not in OCP_NAMES:
        raise ConfigError(f'{path}: localization.ocp={ocp!r}, 가능한 값: {OCP_NAMES}')
    if solver != 'linear_least_squares':  # 선형 solver 는 OCP 를 쓰지 않는다
        try:
            get_ocp(ocp, solver)
        except ValueError as exc:
            raise ConfigError(f'{path}: {exc}') from None
    lm_lambda = _number(_get(section, 'lm_lambda', path, 'localization'), 'localization.lm_lambda', path)
    if lm_lambda < 0:
        raise ConfigError(f'{path}: localization.lm_lambda 는 0 이상이어야 합니다')
    return LocalizationConfig(
        propagation,
        _positive(_get(section, 'sound_speed', path, 'localization'), 'localization.sound_speed', path),
        solver, ocp, lm_lambda)
