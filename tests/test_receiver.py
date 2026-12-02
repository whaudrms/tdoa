"""Arduino Due 프레임 파서 검증 (하드웨어 없이 펌웨어와 같은 바이트열을 만들어 확인)."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from configs.loader import DUE_ADC_CHANNELS
from receiver.receiver import (CHANNEL_STEP_S, load_frame_csv, select_channels, HEADER, MAGIC, SAMPLE_RATE_HZ, FrameError,
                               analyze_frame, read_frame, save_csv)


def firmware_frame(frame_id, samples, tags=True, adc_channels=DUE_ADC_CHANNELS):
    """arduino.c 와 같은 형식: 헤더 + 채널 교대 u16, 상위 4bit 채널 태그."""
    channels, count = samples.shape
    words = samples.T.astype('<u2')
    if tags:
        words = words | (np.array(adc_channels, dtype='<u2') << 12)
    payload = words.tobytes()
    return HEADER.pack(MAGIC, frame_id, count, channels, 0x01, len(payload)) + payload


class Receiver(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.samples = rng.integers(0, 4096, size=(4, 5000), dtype=np.uint16)

    def test_decodes_firmware_frame(self):
        frame, skipped = read_frame(io.BytesIO(firmware_frame(7, self.samples)))
        self.assertEqual((frame.frame_id, frame.flags, skipped), (7, 0x01, 0))
        np.testing.assert_array_equal(frame.samples, self.samples)
        self.assertAlmostEqual(frame.time_s[1], 5e-6)

    def test_resyncs_after_garbage_and_bad_frame(self):
        bad = firmware_frame(1, self.samples, tags=False)
        stream = io.BytesIO(b'xxTD' + bad + firmware_frame(2, self.samples))
        with self.assertRaises(FrameError):
            read_frame(stream)
        frame, _ = read_frame(stream)
        self.assertEqual(frame.frame_id, 2)
        np.testing.assert_array_equal(frame.samples, self.samples)

    def test_pins_come_from_channel_tags(self):
        frame, _ = read_frame(io.BytesIO(firmware_frame(8, self.samples)))
        self.assertEqual(frame.pins, ('A7', 'A6', 'A5', 'A4'))
        a3 = (0, 1, 2, 4)  # 펌웨어가 A4 대신 A3 (CH4) 을 켠 경우
        frame, _ = read_frame(io.BytesIO(firmware_frame(9, self.samples, adc_channels=a3)))
        self.assertEqual(frame.pins, ('A7', 'A6', 'A5', 'A3'))
        np.testing.assert_array_equal(frame.samples, self.samples)

    def test_selects_configured_pins_with_their_slots(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(path='test.yaml', sensor_names=['s1', 's2', 's3'],
                              sensor_pins=('A7', 'A6', 'A4'))
        frame, _ = read_frame(io.BytesIO(firmware_frame(10, self.samples)))
        samples, slots = select_channels(frame.samples, frame.pins, cfg)
        self.assertEqual(slots, [0, 1, 3])
        np.testing.assert_array_equal(samples, self.samples[[0, 1, 3]])
        cfg.sensor_pins = ('A7', 'A6', 'A3')
        with self.assertRaisesRegex(ValueError, 's3=A3'):
            select_channels(frame.samples, frame.pins, cfg)

    def test_rejects_inconsistent_header(self):
        data = bytearray(firmware_frame(3, self.samples))
        data[12:16] = (123).to_bytes(4, 'little')
        with self.assertRaises(FrameError):
            read_frame(io.BytesIO(bytes(data)))

    def test_truncated_stream_times_out(self):
        with self.assertRaises(TimeoutError):
            read_frame(io.BytesIO(firmware_frame(4, self.samples)[:-10]))

    def test_csv_keeps_all_channels_with_pins(self):
        frame, _ = read_frame(io.BytesIO(firmware_frame(5, self.samples)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frame.csv'
            save_csv(frame, path)
            self.assertTrue(path.read_text().startswith('time_s,A7_amplitude,A6_amplitude'))
            signals, pins = load_frame_csv(path)
        self.assertEqual(pins, ('A7', 'A6', 'A5', 'A4'))
        np.testing.assert_array_equal(signals, self.samples)


class Processing(unittest.TestCase):
    @staticmethod
    def burst_frame(arrivals_s, step_s=CHANNEL_STEP_S, noise=2.0):
        """채널 k 를 실제 시각 n/fs + k*step 에서 샘플링한 40kHz 버스트 (ADC 정수값)."""
        rng = np.random.default_rng(1)
        n = np.arange(5000) / SAMPLE_RATE_HZ
        rows = []
        for k, arrival in enumerate(arrivals_s):
            t = n + k * step_s - arrival
            burst = 150 * np.exp(-0.5 * (t / 120e-6) ** 2) * np.sin(2 * np.pi * 40e3 * t)
            rows.append(np.round(2048 + burst + rng.normal(0, noise, n.size)))
        return np.array(rows)

    def test_corrected_tdoa_matches_true_arrivals(self):
        arrivals = np.array([3.0e-3, 3.0e-3 + 37e-6, 3.0e-3 - 12e-6, 3.0e-3 + 81e-6])
        analysis = analyze_frame(self.burst_frame(arrivals, noise=0))
        self.assertTrue(analysis.reliable)
        np.testing.assert_allclose(analysis.tdoa_s, arrivals[1:] - arrivals[0], atol=0.3e-6)

    def test_reference_channel_can_be_chosen(self):
        arrivals = np.array([3.0e-3, 3.0e-3 + 37e-6, 3.0e-3 - 12e-6, 3.0e-3 + 81e-6])
        analysis = analyze_frame(self.burst_frame(arrivals, noise=0), reference=2)
        self.assertEqual(analysis.others, [0, 1, 3])
        np.testing.assert_allclose(analysis.tdoa_s, arrivals[[0, 1, 3]] - arrivals[2], atol=0.3e-6)
        self.assertIsNone(analysis.channel_tdoa(2))
        self.assertAlmostEqual(analysis.channel_tdoa(3), arrivals[3] - arrivals[2], delta=0.3e-6)

    def test_same_signal_on_all_channels_gives_zero_tdoa(self):
        frame = self.burst_frame([3.46e-3] * 4, noise=0)
        np.testing.assert_allclose(analyze_frame(frame).tdoa_s, 0, atol=0.3e-6)
        uncorrected = analyze_frame(frame, step_s=0)
        self.assertLess(uncorrected.tdoa_s[-1], -2e-6)  # 보정 없으면 CH3 가 약 -3us 로 보인다

    def test_subset_uses_board_slots_for_timing(self):
        frame = self.burst_frame([3.46e-3] * 4, noise=0)
        picked = [0, 1, 3]  # A7, A6, A4 만 사용
        analysis = analyze_frame(frame[picked], slots=picked)
        np.testing.assert_allclose(analysis.tdoa_s, 0, atol=0.3e-6)

    def test_noise_only_is_flagged_unreliable(self):
        rng = np.random.default_rng(2)
        analysis = analyze_frame(np.round(2048 + rng.normal(0, 2, (4, 5000))))
        self.assertFalse(analysis.reliable)


if __name__ == '__main__':
    unittest.main()
