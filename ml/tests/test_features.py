import numpy as np

from preprocessing.features import (
    normalize, preemphasis, frame_audio, hamming_window, apply_window, compute_fft, power_spectrum, log_compress, compute_mfcc,
    extract_features
)
from preprocessing.features import (
    hz_to_mel,
    mel_to_hz,
    mel_filterbank,
    apply_mel_filterbank
)

def test_normalize():
    samples = np.array([-32768, 0, 32767], dtype=np.int16)

    expected = np.array([
        -1.0,
        0.0,
        32767 / 32768.0
    ])

    np.testing.assert_allclose(normalize(samples), expected)


def test_preemphasis():
    samples = np.array([0.5, 0.25, -0.5], dtype=np.float32)

    output, previous = preemphasis(samples)

    expected = np.array([
        0.5,
        -0.235,
        -0.7425
    ], dtype=np.float32)

    np.testing.assert_allclose(output, expected, atol=1e-6)

    assert previous == -0.5

def test_preemphasis_continuity():
    samples = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        dtype=np.float32
    )

    # Process all samples at once
    expected, _ = preemphasis(samples)

    # Process samples as two separate captures
    first, previous = preemphasis(samples[:3])

    second, _ = preemphasis(
        samples[3:],
        previous_sample=previous
    )

    combined = np.concatenate([first, second])

    np.testing.assert_allclose(combined, expected, atol=1e-6)

def test_frame_audio():
    samples = np.arange(10, dtype=np.float32)

    frames = frame_audio(
        samples,
        frame_size=4,
        hop_size=2
    )

    expected = np.array([
        [0, 1, 2, 3],
        [2, 3, 4, 5],
        [4, 5, 6, 7],
        [6, 7, 8, 9]
    ], dtype=np.float32)

    np.testing.assert_array_equal(frames, expected)


def test_frame_capture():
    samples = np.arange(1600, dtype=np.float32)

    frames = frame_audio(samples)

    assert frames.shape == (4, 480)

    np.testing.assert_array_equal(
        frames[0], samples[0:480]
    )

    np.testing.assert_array_equal(
        frames[-1], samples[960:1440]
    )

def test_frame_insufficient_samples():
    samples = np.zeros(479, dtype=np.float32)

    frames = frame_audio(samples)

    assert frames.shape == (0, 480)

def test_frame_continuity():
    samples = np.arange(3200, dtype=np.float32)

    # Process the entire signal
    expected = frame_audio(samples)

    # Process the first capture
    first = frame_audio(samples[:1600])

    offset = len(first) * 320

    # Retain unprocessed samples and append next capture
    retained = samples[offset:1600]

    next_capture = np.concatenate([
        retained,
        samples[1600:]
    ])

    second = frame_audio(next_capture)

    combined = np.concatenate([first, second], axis=0)

    np.testing.assert_array_equal(combined, expected)


def test_hamming_window():
    window = hamming_window(5)

    expected = np.array([
        0.08, 0.54, 1.0, 0.54, 0.08
    ], dtype=np.float32)

    np.testing.assert_allclose(window, expected, atol=1e-6)

def test_hamming_window_properties():
    window = hamming_window()

    assert window.shape == (480,)
    assert window.dtype == np.float32

    # Window endpoints
    np.testing.assert_allclose(window[0], 0.08, atol=1e-6)
    np.testing.assert_allclose(window[-1], 0.08, atol=1e-6)

    # Window symmetry
    np.testing.assert_allclose(window, window[::-1])

    # All coefficients should fall within the expected range
    assert np.all(window >= 0.08 - 1e-6)
    assert np.all(window <= 1.0)

def test_apply_window():
    frame = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    window = hamming_window(5)

    output = apply_window(frame, window)

    expected = np.array([
        0.08, 1.08, 3.0, 2.16, 0.4
    ], dtype=np.float32)

    np.testing.assert_allclose(output, expected, atol=1e-6)

def test_apply_window_multiple_frames():
    frames = np.ones((4, 480), dtype=np.float32)
    window = hamming_window()

    output = apply_window(frames, window)

    assert output.shape == frames.shape

    for frame in output:
        np.testing.assert_allclose(frame, window)


def test_fft_shape():
    frame = np.zeros(480, dtype=np.float32)

    spectrum = compute_fft(frame)

    assert spectrum.shape == (257,)
    assert spectrum.dtype == np.complex64


def test_fft_silence():
    frame = np.zeros(480, dtype=np.float32)

    spectrum = compute_fft(frame)
    power = power_spectrum(spectrum)

    np.testing.assert_array_equal(
        power,
        np.zeros(257)
    )


def test_fft_impulse():
    frame = np.zeros(480, dtype=np.float32)
    frame[0] = 1.0

    spectrum = compute_fft(frame)

    np.testing.assert_allclose(
        spectrum.real, 1.0, atol=1e-6
    )

    np.testing.assert_allclose(
        spectrum.imag, 0.0, atol=1e-6
    )


def test_fft_dc():
    frame = np.ones(512, dtype=np.float32)

    spectrum = compute_fft(frame)

    np.testing.assert_allclose(
        spectrum[0], 512.0, atol=1e-6
    )

    np.testing.assert_allclose(
        spectrum[1:], 0.0, atol=1e-6
    )

def test_fft_sine_wave():
    sample_rate = 16000
    frequency = 1000

    t = np.arange(480) / sample_rate

    frame = np.sin(
        2 * np.pi * frequency * t
    ).astype(np.float32)

    windowed = apply_window(frame, hamming_window())

    spectrum = compute_fft(windowed)
    power = power_spectrum(spectrum)

    peak_bin = np.argmax(power)

    assert peak_bin == 32

def test_power_spectrum():
    spectrum = np.array([
        3 + 4j,
        1 + 2j,
        0 + 0j,
        -2 - 3j
    ], dtype=np.complex64)

    expected = np.array([
        25, 5, 0, 13
    ], dtype=np.float32)

    np.testing.assert_allclose(
        power_spectrum(spectrum), expected
    )

def test_fft_multiple_frames():
    frames = np.ones((4, 480), dtype=np.float32)

    spectrum = compute_fft(frames)
    power = power_spectrum(spectrum)

    assert spectrum.shape == (4, 257)
    assert power.shape == (4, 257)
    assert power.dtype == np.float32

    assert np.all(np.isfinite(power))
    assert np.all(power >= 0)

def test_fft_zero_padding():
    rng = np.random.default_rng(42)

    frame = rng.random(480).astype(np.float32)

    padded = np.pad(frame, (0, 32))

    implicit = compute_fft(frame)
    explicit = compute_fft(padded)

    np.testing.assert_allclose(
        implicit, explicit, atol=1e-6
    )

def test_hz_to_mel():
    np.testing.assert_allclose(
        hz_to_mel(0), 0.0, atol=1e-6
    )

    np.testing.assert_allclose(
        hz_to_mel(1000), 1000.0, atol=0.1
    )

def test_mel_conversion_roundtrip():
    frequencies = np.array([
        0, 100, 500, 1000, 4000, 8000
    ], dtype=np.float64)

    reconstructed = mel_to_hz(
        hz_to_mel(frequencies)
    )

    np.testing.assert_allclose(
        reconstructed,
        frequencies,
        atol=1e-6
    )


def test_mel_filterbank_properties():
    filters = mel_filterbank()

    assert filters.shape == (40, 257)
    assert filters.dtype == np.float32

    assert np.all(np.isfinite(filters))
    assert np.all(filters >= 0.0)
    assert np.all(filters <= 1.0)

    # Every filter should cover at least one FFT bin
    assert np.all(np.sum(filters, axis=1) > 0)

def test_mel_filterbank_order():
    filters = mel_filterbank()

    peak_bins = np.argmax(filters, axis=1)

    assert np.all(np.diff(peak_bins) > 0)

def test_mel_filterbank_silence():
    power = np.zeros(257, dtype=np.float32)

    energies = apply_mel_filterbank(
        power, mel_filterbank()
    )

    np.testing.assert_array_equal(
        energies, np.zeros(40)
    )

def test_mel_filterbank_single_bin():
    filters = mel_filterbank()

    power = np.zeros(257, dtype=np.float32)
    power[32] = 10.0

    energies = apply_mel_filterbank(power, filters)

    expected = 10.0 * filters[:, 32]

    np.testing.assert_allclose(
        energies, expected, atol=1e-6
    )

def test_mel_filterbank_multiple_frames():
    filters = mel_filterbank()

    power = np.ones((49, 257), dtype=np.float32)

    energies = apply_mel_filterbank(power, filters)

    assert energies.shape == (49, 40)
    assert energies.dtype == np.float32

    expected = np.sum(filters, axis=1)

    for frame in energies:
        np.testing.assert_allclose(
            frame, expected, atol=1e-6
        )

def test_log_compress():
    energies = np.array([
        1.0, np.e, np.e**2
    ], dtype=np.float32)

    expected = np.array([
        0.0, 1.0, 2.0
    ], dtype=np.float32)

    np.testing.assert_allclose(
        log_compress(energies), expected, atol=1e-6
    )


def test_log_compress_floor():
    energies = np.array([
        0.0, 1e-15, 1e-10
    ], dtype=np.float32)

    output = log_compress(energies)

    assert np.all(np.isfinite(output))

    np.testing.assert_allclose(
        output, np.log(1e-10), atol=1e-6
    )


def test_log_compress_multiple_frames():
    energies = np.ones((50, 40), dtype=np.float32)

    output = log_compress(energies)

    assert output.shape == (50, 40)
    assert output.dtype == np.float32

    np.testing.assert_array_equal(
        output, np.zeros((50, 40))
    )

def test_mfcc_shape():
    energies = np.ones(40, dtype=np.float32)

    coefficients = compute_mfcc(energies)

    assert coefficients.shape == (13,)
    assert coefficients.dtype == np.float32


def test_mfcc_constant():
    energies = np.ones(40, dtype=np.float32)

    coefficients = compute_mfcc(energies)

    np.testing.assert_allclose(
        coefficients[0], 40.0, atol=1e-5
    )

    np.testing.assert_allclose(
        coefficients[1:], 0.0, atol=1e-5
    )

def test_mfcc_direct_calculation():
    rng = np.random.default_rng(42)

    energies = rng.random(40).astype(np.float32)

    expected = np.zeros(13)

    for n in range(13):
        for m in range(40):
            expected[n] += energies[m] * np.cos(
                np.pi * n * (m + 0.5) / 40
            )

    actual = compute_mfcc(energies)

    np.testing.assert_allclose(
        actual, expected, atol=1e-5
    )

def test_mfcc_multiple_frames():
    rng = np.random.default_rng(42)

    energies = rng.random((50, 40)).astype(np.float32)

    coefficients = compute_mfcc(energies)

    assert coefficients.shape == (50, 13)
    assert np.all(np.isfinite(coefficients))

    for i in range(50):
        np.testing.assert_allclose(
            coefficients[i],
            compute_mfcc(energies[i]),
            atol=1e-5
        )

def test_extract_features_silence():
    samples = np.zeros(16000, dtype=np.int16)

    features = extract_features(samples)

    assert features.shape == (49, 13)
    assert np.all(np.isfinite(features))

    expected_c0 = 40 * np.log(1e-10)

    np.testing.assert_allclose(
        features[:, 0], expected_c0, atol=1e-3
    )

    np.testing.assert_allclose(
        features[:, 1:], 0.0, atol=1e-3
    )

def test_extract_features_random():
    rng = np.random.default_rng(42)

    samples = rng.integers(
        -32768, 32768,
        size=16000,
        dtype=np.int16
    )

    features = extract_features(samples)

    assert features.shape == (49, 13)
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))

def test_extract_features_observation():
    samples = np.zeros(16160, dtype=np.int16)

    features = extract_features(samples)

    assert features.shape == (50, 13)

def test_extract_features_short_audio():
    samples = np.zeros(100, dtype=np.int16)

    features = extract_features(samples)

    assert features.shape == (0, 13)