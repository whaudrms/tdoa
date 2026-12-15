"""Four-receiver offline ultrasonic TDOA processing (rx0 reference).

CSV -> DC removal -> Butterworth filter -> Hilbert envelope ->
reference-channel cross-correlation -> three-point parabolic interpolation.
Positive TDOA means the target received later than rx0. Peak times are diagnostic.

Filter (configs/*.yaml signal.filter_*; default 4th-order zero-phase band-pass):
    filter_type  bandpass (low_hz..high_hz) | highpass (above low_hz)
    filter_order Butterworth order N (a band-pass design has 2N poles)
    filter_phase zero-phase (sosfiltfilt) | causal (sosfilt, real-time capable)
A causal filter delays every channel by the same group delay, so TDOA is unaffected,
but absolute envelope peak times move later.

Run: python3 -m signal_process.tdoa_signal_processing --no-show
"""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import (
    butter,
    sosfilt,
    sosfiltfilt,
    hilbert,
    correlate,
    correlation_lags,
)


# ============================================================
# USER SETTINGS
# ============================================================

# 센서 선택, 샘플링 속도, 필터 대역 등은 configs/offline.yaml 에서 바꾼다.
from configs.loader import (load_offline_config, FILTER_TYPES, FILTER_PHASES,
                            DEFAULT_FILTER_TYPE, DEFAULT_FILTER_ORDER, DEFAULT_FILTER_PHASE)

OFFLINE_CONFIG = load_offline_config()
SAMPLE_RATE_HZ = OFFLINE_CONFIG.sample_rate_hz
RX_COLUMNS = list(OFFLINE_CONFIG.sensor_names)
CSV_FILES = list(OFFLINE_CONFIG.sensor_files)
SENSOR_COORDINATES = OFFLINE_CONFIG.sensors.tolist()

TIME_COLUMN = "time_s"

LOW_HZ = OFFLINE_CONFIG.signal.low_hz
HIGH_HZ = OFFLINE_CONFIG.signal.high_hz
FILTER_ORDER = DEFAULT_FILTER_ORDER

SOUND_SPEED = OFFLINE_CONFIG.localization.sound_speed  # m/s

SHOW_PLOTS = True


# ============================================================
# LOAD DATA
# ============================================================

def load_measurement(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Measurement file not found: {path.resolve()}"
        )

    data = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8-sig'))
    columns = data.dtype.names or ()

    sensor_columns = [f's{i}_amplitude' for i in range(1, 5)]
    if TIME_COLUMN not in columns:
        raise ValueError('CSV requires time_s')
    if all(name in columns for name in sensor_columns):
        selected = sensor_columns
        if set(name for name in columns if name.endswith('_amplitude')) != set(selected):
            raise ValueError('Expected exactly four sensor amplitude columns')
    elif all(name in columns for name in RX_COLUMNS):
        selected = RX_COLUMNS
        if any(name.startswith('rx') and name[2:].isdigit() and name not in selected
               for name in columns):
            raise ValueError('Receiver columns must match selected sensors')
    else:
        raise ValueError(f'CSV requires s1_amplitude through s4_amplitude, or {RX_COLUMNS}')
    time_s = np.asarray(data[TIME_COLUMN], dtype=float)
    signals = np.vstack([np.asarray(data[name], dtype=float) for name in selected])

    if signals.shape[1] != len(time_s):
        raise ValueError("Time and receiver signal lengths do not match.")

    if len(time_s) < 32:
        raise ValueError(
            f"Too few samples ({len(time_s)}). Capture a longer record."
        )

    if not np.all(np.isfinite(time_s)):
        raise ValueError("time_s contains NaN or infinite values.")

    if not np.all(np.isfinite(signals)):
        raise ValueError("Receiver data contains NaN or infinite values.")

    return time_s, signals


# ============================================================
# SAMPLING RATE
# ============================================================

def calculate_sampling_rate(time_s, high_hz=HIGH_HZ):
    time_s = np.asarray(time_s, dtype=float)
    if time_s.ndim != 1 or len(time_s) < 32 or not np.isfinite(time_s).all():
        raise ValueError('At least 32 finite time samples are required')
    steps = np.diff(time_s)
    if np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=1e-5, atol=0):
        raise ValueError('Time samples must be increasing and uniformly spaced')
    fs = 1 / np.mean(steps)
    if not np.isfinite(high_hz) or not 0 < high_hz < fs / 2:
        raise ValueError('Require 0 < high_hz < sample_rate / 2')
    return fs


# ============================================================
# PREPARE FILTER ONCE
# ============================================================

def check_filter_options(filter_type, filter_order, filter_phase):
    if filter_type not in FILTER_TYPES:
        raise ValueError(f'filter_type must be one of {FILTER_TYPES}')
    if filter_phase not in FILTER_PHASES:
        raise ValueError(f'filter_phase must be one of {FILTER_PHASES}')
    if (not isinstance(filter_order, (int, np.integer)) or isinstance(filter_order, bool)
            or filter_order < 1):
        raise ValueError('filter_order must be a positive integer')


def filter_top_hz(low_hz, high_hz, filter_type=DEFAULT_FILTER_TYPE):
    """Highest design frequency, which must stay below Nyquist."""
    return high_hz if filter_type == 'bandpass' else low_hz


def make_filter(fs, low_hz=LOW_HZ, high_hz=HIGH_HZ, filter_type=DEFAULT_FILTER_TYPE,
                filter_order=FILTER_ORDER):
    """Butterworth SOS. bandpass: low_hz..high_hz; highpass: cutoff low_hz (high_hz unused)."""
    check_filter_options(filter_type, filter_order, DEFAULT_FILTER_PHASE)
    if filter_type == 'bandpass':
        if not 0 < low_hz < high_hz < fs / 2:
            raise ValueError('Require 0 < low_hz < high_hz < sample_rate / 2')
        band = [low_hz, high_hz]
    else:
        if not 0 < low_hz < fs / 2:
            raise ValueError('Require 0 < low_hz < sample_rate / 2 for a high-pass filter')
        band = low_hz
    return butter(
        int(filter_order),
        band,
        btype=filter_type,
        fs=fs,
        output="sos",
    )


# ============================================================
# PROCESS ONE CHANNEL
#
# raw -> DC removal -> filter -> Hilbert -> envelope
# ============================================================

def process_channel(raw_signal, sos, filter_phase=DEFAULT_FILTER_PHASE):
    raw_signal = np.asarray(raw_signal, dtype=float)

    centered = raw_signal - np.mean(raw_signal)

    if filter_phase == 'zero-phase':
        # Offline forward/backward filtering: no delay, squared magnitude response.
        filtered = sosfiltfilt(sos, centered)
    else:
        # Single causal pass: real-time capable, delayed by the filter's group delay.
        filtered = sosfilt(sos, centered)

    analytic = hilbert(filtered)
    envelope = np.abs(analytic)

    return filtered, envelope


# ============================================================
# PROCESS ALL CHANNELS
# ============================================================

def process_all_channels(signals, fs, low_hz=LOW_HZ, high_hz=HIGH_HZ,
                         filter_type=DEFAULT_FILTER_TYPE, filter_order=FILTER_ORDER,
                         filter_phase=DEFAULT_FILTER_PHASE):
    if signals.ndim != 2 or signals.shape[0] < 1:
        raise ValueError(
            "Expected at least one receiver channel."
        )
    check_filter_options(filter_type, filter_order, filter_phase)

    sos = make_filter(fs, low_hz, high_hz, filter_type, filter_order)

    filtered = np.zeros_like(signals, dtype=float)
    envelopes = np.zeros_like(signals, dtype=float)

    for ch in range(signals.shape[0]):
        filtered[ch], envelopes[ch] = process_channel(
            signals[ch],
            sos,
            filter_phase,
        )

    return filtered, envelopes


# ============================================================
# SUB-SAMPLE PARABOLIC INTERPOLATION
# ============================================================

def parabolic_peak_index(y, peak_index):
    if peak_index <= 0 or peak_index >= len(y) - 1:
        return float(peak_index)

    y_minus = float(y[peak_index - 1])
    y_zero = float(y[peak_index])
    y_plus = float(y[peak_index + 1])

    denominator = y_minus - 2.0 * y_zero + y_plus

    if denominator == 0.0:
        return float(peak_index)

    delta = 0.5 * (y_minus - y_plus) / denominator

    if not np.isfinite(delta) or abs(delta) > 1.0:
        return float(peak_index)

    return float(peak_index) + delta


# ============================================================
# CROSS-CORRELATION BETWEEN RX1 AND ONE OTHER RX
#
# dT1i = Ti - T1
# positive => RXi is later than RX1
# ============================================================

def estimate_pair_tdoa(reference_envelope, target_envelope, fs):
    x_ref = (
        np.asarray(reference_envelope, dtype=float)
        - np.mean(reference_envelope)
    )
    x_target = (
        np.asarray(target_envelope, dtype=float)
        - np.mean(target_envelope)
    )

    std_ref = float(np.std(x_ref))
    std_target = float(np.std(x_target))

    eps = np.finfo(float).eps

    if std_ref <= eps or std_target <= eps:
        raise ValueError("A receiver envelope has essentially no variation.")

    # Normalize amplitude so receiver gain differences do not dominate.
    x_ref = x_ref / std_ref
    x_target = x_target / std_target

    # correlate(target, reference):
    # positive lag when target arrives later than reference.
    corr = correlate(
        x_target,
        x_ref,
        mode="full",
        method="fft",
    )

    lags = correlation_lags(
        len(x_target),
        len(x_ref),
        mode="full",
    )

    peak_index = int(np.argmax(corr))

    interpolated_index = parabolic_peak_index(
        corr,
        peak_index,
    )

    fractional_offset = interpolated_index - peak_index
    lag_samples = float(lags[peak_index]) + fractional_offset

    tdoa_s = lag_samples / fs

    return tdoa_s, lag_samples, corr, lags


# ============================================================
# RX1-REFERENCE TDOA VECTOR (one entry per non-reference channel)
#
# output:
# [dT12, dT13, dT14] for four channels
# ============================================================

def estimate_all_tdoas(envelopes, fs):
    if envelopes.ndim != 2 or envelopes.shape[0] < 2:
        raise ValueError("At least two envelopes are required.")

    reference = envelopes[0]

    tdoa_s = np.zeros(envelopes.shape[0] - 1, dtype=float)
    lag_samples = np.zeros(envelopes.shape[0] - 1, dtype=float)

    correlation_data = []

    for i in range(1, envelopes.shape[0]):
        (
            tdoa_s[i - 1],
            lag_samples[i - 1],
            corr,
            lags,
        ) = estimate_pair_tdoa(
            reference,
            envelopes[i],
            fs,
        )

        correlation_data.append((corr, lags))

    return tdoa_s, lag_samples, correlation_data


# ============================================================
# COMPLETE PROCESSING AND DIAGNOSTICS
# ============================================================

def process_signals(time_s, raw, low_hz=30_000, high_hz=50_000,
                    search_range_ms=None, *, filter_type=DEFAULT_FILTER_TYPE,
                    filter_order=FILTER_ORDER, filter_phase=DEFAULT_FILTER_PHASE):
    """Return filtered signals, Hilbert envelopes, and peak sample indices.

    raw has shape (channels, samples). Peaks are envelope maxima, not onsets.
    zero-phase filtering uses future samples and is for offline analysis;
    causal filtering shifts the peaks by the filter's group delay.
    """
    time_s = np.asarray(time_s, dtype=float)
    raw = np.asarray(raw, dtype=float)
    if time_s.ndim != 1 or len(time_s) < 32:
        raise ValueError('At least 32 time samples are required')
    if raw.ndim != 2 or raw.shape[1] != len(time_s) or raw.shape[0] == 0:
        raise ValueError('raw must have shape (channels, samples)')
    if not np.isfinite(time_s).all() or not np.isfinite(raw).all():
        raise ValueError('Time and signals must be finite')
    check_filter_options(filter_type, filter_order, filter_phase)
    fs = calculate_sampling_rate(time_s, filter_top_hz(low_hz, high_hz, filter_type))
    filtered, envelope = process_all_channels(raw, fs, low_hz, high_hz,
                                              filter_type, filter_order, filter_phase)
    mask = np.ones(len(time_s), dtype=bool)
    if search_range_ms is not None:
        limits = np.asarray(search_range_ms, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('Search range requires finite START < END in ms')
        mask = (time_s * 1000 >= limits[0]) & (time_s * 1000 <= limits[1])
        if not mask.any():
            raise ValueError('Search range contains no samples')
    candidates = np.flatnonzero(mask)
    peaks = candidates[np.argmax(envelope[:, mask], axis=1)]
    return filtered, envelope, peaks


def process_measurement(time_s, raw, low_hz=30_000, high_hz=50_000,
                        search_range_ms=None, reference=0, *, filter_type=DEFAULT_FILTER_TYPE,
                        filter_order=FILTER_ORDER, filter_phase=DEFAULT_FILTER_PHASE):
    """Return legacy peak diagnostics plus correlation TDOA in channel order.

    Filtering uses the full record; correlation uses the selected common interval.
    Peak times are diagnostic only and are never used for localization.
    Filter options are described in the module docstring.
    """
    time_s = np.asarray(time_s, dtype=float)
    filtered, envelope, peaks = process_signals(
        time_s, raw, low_hz, high_hz, search_range_ms, filter_type=filter_type,
        filter_order=filter_order, filter_phase=filter_phase)
    mask = np.ones(len(time_s), dtype=bool)
    if search_range_ms is not None:
        mask = ((time_s * 1000 >= search_range_ms[0]) &
                (time_s * 1000 <= search_range_ms[1]))
    if mask.sum() < 3:
        raise ValueError('Correlation search range requires at least three samples')
    if not 0 <= reference < len(envelope):
        raise ValueError('Invalid reference channel')
    order = [reference] + [i for i in range(len(envelope)) if i != reference]
    fs = calculate_sampling_rate(time_s, filter_top_hz(low_hz, high_hz, filter_type))
    tdoa, lag_samples, correlation_data = estimate_all_tdoas(envelope[order][:, mask], fs)
    return dict(filtered=filtered, envelope=envelope, peaks=peaks,
                peak_times=time_s[peaks], tdoa=tdoa, lag_samples=lag_samples,
                correlation_data=correlation_data)


# ============================================================
# PLOTS
# ============================================================

def show_signal_plots(time_s, signals, filtered, envelopes,
                      low_hz=LOW_HZ, high_hz=HIGH_HZ, show=True):
    import matplotlib.pyplot as plt

    figures = []
    time_ms = time_s * 1e3

    figures.append(plt.figure())
    for i in range(len(signals)):
        plt.plot(
            time_ms,
            signals[i],
            label=f"RX{i + 1}",
        )
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.title("Raw Ultrasonic Signals")
    plt.legend()
    plt.grid(True)

    figures.append(plt.figure())
    for i in range(len(signals)):
        plt.plot(
            time_ms,
            filtered[i],
            label=f"RX{i + 1}",
        )
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.title("Filtered Signals")
    plt.legend()
    plt.grid(True)

    figures.append(plt.figure())
    for i in range(len(signals)):
        plt.plot(
            time_ms,
            envelopes[i],
            label=f"RX{i + 1}",
        )
    plt.xlabel("Time [ms]")
    plt.ylabel("Envelope amplitude")
    plt.title("Hilbert Envelopes")
    plt.legend()
    plt.grid(True)

    if show:
        plt.show()
    return figures


def show_correlation_plots(correlation_data, fs, tdoa_s, show=True):
    import matplotlib.pyplot as plt

    figures = []
    for i, (corr, lags) in enumerate(correlation_data, start=2):
        lag_us = lags / fs * 1e6
        tdoa_us = tdoa_s[i - 2] * 1e6

        figures.append(plt.figure())
        plt.plot(lag_us, corr)
        plt.axvline(
            tdoa_us,
            linestyle="--",
            label=f"dT1{i} = {tdoa_us:.3f} us",
        )
        plt.xlabel("Lag [us]")
        plt.ylabel("Correlation")
        plt.title(f"Envelope Cross-Correlation: RX1 vs RX{i}")
        plt.legend()
        plt.grid(True)

    if show:
        plt.show()
    return figures


def plot_processed(time_s, raw, filtered, envelope, peaks, labels,
                   output=None, show=True, time_range_ms=None, close=True, tdoa=None, reference=0):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(labels), 1, sharex=True, sharey=True,
                             figsize=(12, 2.2 * len(labels)), squeeze=False,
                             constrained_layout=True)
    time_ms = time_s * 1000
    for i, ax in enumerate(axes[:, 0]):
        peak = peaks[i]
        ax.plot(time_ms, raw[i] - np.mean(raw[i]), color='gray', alpha=0.35,
                linewidth=0.6, label='Raw (DC removed)')
        ax.plot(time_ms, filtered[i], color='tab:blue', linewidth=0.8, label='Filtered')
        ax.plot(time_ms, envelope[i], color='tab:orange', linewidth=1.4, label='Envelope')
        ax.scatter(time_ms[peak], envelope[i, peak], color='red', zorder=5)
        ax.axvline(time_ms[peak], color='red', linestyle='--', linewidth=1,
                   label=f'Envelope peak (diagnostic): {time_ms[peak]:.4f} ms')
        if tdoa is not None:
            delays = np.insert(tdoa, reference, 0.0)
            ax.text(0.02, 0.92, f'Envelope xcorr vs {labels[reference]}: {delays[i] * 1e6:+.3f} us',
                    transform=ax.transAxes, va='top', fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))
        ax.set_ylabel(f'{labels[i]}\nAmplitude [a.u.]')
        ax.grid(alpha=0.25)
        ax.legend(loc='upper right', fontsize=8, ncol=2)
    axes[0, 0].set_title('Processed ultrasound: diagnostic peaks; TDOA from envelope correlation')
    axes[-1, 0].set_xlabel('Time since recording start [ms]')
    if time_range_ms is not None:
        axes[-1, 0].set_xlim(*time_range_ms)
    if output:
        fig.savefig(output, dpi=160)
        print(f'Processed plot saved to: {output}')
    if show:
        plt.show()
    if close:
        plt.close(fig)
    return fig


def print_peak_times(time_s, peaks, labels, tdoa=None):
    """Print diagnostic peak times and optional correlation TDOA."""
    peak_times = time_s[peaks]
    reference = labels.index('S1') if 'S1' in labels else 0
    print(f'Sample rate: {1 / np.mean(np.diff(time_s)):.1f} Hz/channel')
    print('Envelope maximum times (not first-arrival times):')
    print('Sensor  Sample   Peak [s]      Peak [ms] (diagnostic only)')
    for label, index, peak_time in zip(labels, peaks, peak_times):
        print(f'{label:<7} {index:<8} {peak_time:.9f}   {peak_time * 1000:.6f}')
    if tdoa is not None:
        print(f'Envelope cross-correlation TDOA relative to {labels[reference]}:')
        others = [label for i, label in enumerate(labels) if i != reference]
        for label, delay in zip(others, tdoa):
            print(f'{label} - {labels[reference]}: {delay * 1e6:+.3f} us')
        print('TDOA [s] (other channels in CSV order):')
        print(tdoa)


# ============================================================
# MAIN
# ============================================================

def make_demo_measurement():
    """Generate deterministic 4-channel synthetic bursts in memory only."""
    fs = 500_000.0
    time_s = np.arange(4000) / fs
    delays = np.array([0.0, 120e-6, -80e-6, 240e-6])
    rng = np.random.default_rng(42)
    signals = []
    for delay in delays:
        local_time = time_s - (0.003 + delay)
        burst = np.exp(-0.5 * (local_time / 0.00012)**2)
        signals.append(burst * np.cos(2 * np.pi * 40_000 * local_time)
                       + rng.normal(0, 0.005, len(time_s)))
    return time_s, np.asarray(signals), delays[1:]


def load_rx1(path):
    """Read values in file order, ignoring the CSV sample index."""
    data = np.atleast_1d(np.genfromtxt(
        path, delimiter=',', names=True, encoding='utf-8-sig'))
    columns = data.dtype.names or ()
    column = next((name for name in ('value', 'rx1', 's1_amplitude')
                   if name in columns), None)
    if column is None:
        raise ValueError('CSV requires value, rx1 or s1_amplitude')
    raw = np.asarray(data[column], dtype=float)
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError('RX1 requires finite sample values')
    time_s = np.asarray(data[TIME_COLUMN], dtype=float) if TIME_COLUMN in columns else None
    return time_s, raw[None, :]


def plot_rx1(raw, time_s=None, result=None, output=None, show=True,
             time_range_ms=None):
    """Keep four receiver panels; only RX1 contains data."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 11), constrained_layout=True)
    layout = fig.add_gridspec(4, 1, height_ratios=[3, 1, 1, 1])
    rx1_layout = layout[0].subgridspec(2 if result is not None else 1, 1)
    ax = fig.add_subplot(rx1_layout[0])
    x = np.arange(raw.shape[1]) if time_s is None else time_s * 1000
    ax.plot(x, raw[0], color='gray', linewidth=0.8, label='Raw')
    ax.set_title('RX1: raw signal')
    ax.set_ylabel('Raw amplitude [a.u.]')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right')
    if result is not None:
        filtered, envelope, peaks = result
        ax = fig.add_subplot(rx1_layout[1], sharex=ax)
        ax.plot(x, filtered[0], linewidth=0.8, label='Filtered')
        ax.plot(x, envelope[0], linewidth=1.2, label='Envelope')
        ax.scatter(x[peaks[0]], envelope[0, peaks[0]], color='red', zorder=5)
        ax.set_title('RX1: filtered signal and Hilbert envelope (DC removed)')
        ax.set_ylabel('Amplitude [a.u.]')
    ax.set_xlabel('Sample index' if time_s is None else 'Time since recording start [ms]')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right')
    if time_range_ms is not None:
        ax.set_xlim(*time_range_ms)
    for i in range(2, 5):
        empty_ax = fig.add_subplot(layout[i - 1])
        empty_ax.set_title(f'RX{i}')
        empty_ax.set_axis_off()
    if output:
        fig.savefig(output, dpi=160)
        print(f'RX1 plot saved to: {output}')
    if show:
        plt.show()
    plt.close(fig)
    return fig


def load_sensor_samples(paths, sample_rate):
    """Stack separate value CSVs in rx0..rx3 order without sorting indices."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError('Sample rate must be positive and finite')
    if len(paths) != len(RX_COLUMNS):
        raise ValueError(f'Expected {len(RX_COLUMNS)} sensor CSV files')
    channels = [load_rx1(path)[1][0] for path in paths]
    if len({len(channel) for channel in channels}) != 1:
        raise ValueError('All sensor CSV files must have the same sample count')
    raw = np.vstack(channels)
    return np.arange(raw.shape[1]) / sample_rate, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--csv', type=Path, help='Combined four-channel CSV with time_s')
    source.add_argument('--sensor-csvs', nargs=len(RX_COLUMNS), type=Path,
                        metavar='CSV',
                        help='Separate value CSVs; defaults to each sensor sample_1')
    source.add_argument('--demo', action='store_true')
    parser.add_argument('--propagation', choices=('auto', 'one-way', 'round-trip'),
                        default='auto',
                        help='auto: sensor files use configs/offline.yaml; demo/combined CSV one-way')
    parser.add_argument('--low-hz', type=float, default=LOW_HZ)
    parser.add_argument('--high-hz', type=float, default=HIGH_HZ)
    parser.add_argument('--search-range-ms', nargs=2, type=float, metavar=('START', 'END'),
                        default=OFFLINE_CONFIG.signal.search_range_ms,
                        help='Envelope correlation / peak diagnostic and plot interval [ms]')
    parser.add_argument('--save', type=Path)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--sample-rate', type=float,
                        help='Sampling rate [Hz]; separate CSVs default to 500 kHz (2 us)')
    parser.add_argument('--sound-speed', type=float, default=SOUND_SPEED)
    args = parser.parse_args()
    if not np.isfinite(args.sound_speed) or args.sound_speed <= 0:
        parser.error('--sound-speed must be positive and finite')
    try:
        if args.demo:
            time_s, raw, true_tdoa = make_demo_measurement()
        elif args.csv:
            time_s, raw = load_measurement(args.csv)
        else:
            paths = args.sensor_csvs or CSV_FILES
            time_s, raw = load_sensor_samples(
                paths, SAMPLE_RATE_HZ if args.sample_rate is None else args.sample_rate)
            for label, path in zip(RX_COLUMNS, paths):
                print(f'{label}: {path}')
        if args.sample_rate is not None:
            if not np.isfinite(args.sample_rate) or args.sample_rate <= 0:
                raise ValueError('--sample-rate must be positive and finite')
            time_s = np.arange(raw.shape[1]) / args.sample_rate
        elif time_s is None:
            time_s = np.arange(raw.shape[1]) / SAMPLE_RATE_HZ
        if time_s is None and args.search_range_ms is not None:
            raise ValueError('--search-range-ms requires time_s or --sample-rate')
        result = process_measurement(
            time_s, raw, args.low_hz, args.high_hz, args.search_range_ms,
            **OFFLINE_CONFIG.signal.filter_options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'{len(raw)} receivers, {raw.shape[1]} samples/channel')
    print_peak_times(time_s, result['peaks'], RX_COLUMNS, result['tdoa'])
    print('Lag [samples]:', result['lag_samples'])
    if args.propagation == 'auto':
        round_trip = not args.demo and args.csv is None and OFFLINE_CONFIG.localization.round_trip
    else:
        round_trip = args.propagation == 'round-trip'
    localization_tdoa = result['tdoa'] / (2.0 if round_trip else 1.0)
    print('Propagation:', 'round-trip' if round_trip else 'one-way')
    print('Localization TDOA [us]:', localization_tdoa * 1e6)
    print('Distance differences [mm]:', localization_tdoa * args.sound_speed * 1000)
    plot_processed(time_s, raw, result['filtered'], result['envelope'], result['peaks'],
                   RX_COLUMNS, args.save, SHOW_PLOTS and not args.no_show,
                   args.search_range_ms, tdoa=result['tdoa'])


if __name__ == '__main__':
    main()
