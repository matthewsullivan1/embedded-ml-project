import numpy as np
from scipy.fft import rfft, dct

def normalize(samples: np.ndarray) -> np.ndarray:
    return samples.astype(np.float32) / 32768.0

def preemphasis(
    samples: np.ndarray,
    alpha: float = 0.97,
    previous_sample: float = 0.0
) -> tuple[np.ndarray, float]:

    if samples.size == 0:
        return samples.copy(), previous_sample

    output = np.empty_like(samples)

    output[0] = samples[0] - alpha * previous_sample
    output[1:] = samples[1:] - alpha * samples[:-1]

    return output, float(samples[-1])

def frame_audio(
    samples: np.ndarray,
    frame_size: int = 480,
    hop_size: int = 320
) -> np.ndarray:

    if samples.size < frame_size:
        return np.empty((0, frame_size), dtype=samples.dtype)

    windows = np.lib.stride_tricks.sliding_window_view(
        samples, frame_size
    )

    return windows[::hop_size]

def hamming_window(frame_size: int = 480) -> np.ndarray:
    return np.hamming(frame_size).astype(np.float32)

def apply_window(
    frames: np.ndarray,
    window: np.ndarray
) -> np.ndarray:

    return frames * window


def compute_fft(
    frames: np.ndarray,
    fft_size: int = 512
) -> np.ndarray:

    return rfft(frames, n=fft_size, axis=-1)


def power_spectrum(spectrum: np.ndarray) -> np.ndarray:

    return spectrum.real**2 + spectrum.imag**2


def hz_to_mel(frequency):
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int = 16000,
    fft_size: int = 512,
    num_mel_filters: int = 40,
    min_freq: float = 0.0,
    max_freq: float | None = None
) -> np.ndarray:

    if max_freq is None:
        max_freq = sample_rate / 2.0

    mel_points = np.linspace(
        hz_to_mel(min_freq),
        hz_to_mel(max_freq),
        num_mel_filters + 2
    )

    frequencies = mel_to_hz(mel_points)

    fft_frequencies = np.fft.rfftfreq(
        fft_size, d=1.0 / sample_rate
    )

    filters = np.zeros(
        (num_mel_filters, fft_size // 2 + 1),
        dtype=np.float32
    )

    for m in range(num_mel_filters):

        left = frequencies[m]
        center = frequencies[m + 1]
        right = frequencies[m + 2]

        rising = (fft_frequencies - left) / (center - left)
        falling = (right - fft_frequencies) / (right - center)

        filters[m] = np.maximum(
            0.0, np.minimum(rising, falling)
        )

    return filters 

def apply_mel_filterbank(
    power: np.ndarray,
    filters: np.ndarray
) -> np.ndarray:

    return power @ filters.T


def log_compress(
    energies: np.ndarray,
    epsilon: float = 1e-10
) -> np.ndarray:

    return np.log(np.maximum(energies, epsilon))

def compute_mfcc(
    log_mel_energies: np.ndarray,
    num_mfcc: int = 13
) -> np.ndarray:

    coefficients = dct(
        log_mel_energies,
        type=2,
        axis=-1,
        norm=None
    ) / 2.0

    return coefficients[..., :num_mfcc]

def extract_features(
    samples: np.ndarray,
    sample_rate: int = 16000,
    frame_size: int = 480,
    hop_size: int = 320,
    fft_size: int = 512,
    num_mel_filters: int = 40,
    num_mfcc: int = 13,
    alpha: float = 0.97
) -> np.ndarray:

    normalized = normalize(samples)

    emphasized, _ = preemphasis(normalized, alpha)

    frames = frame_audio(
        emphasized, frame_size, hop_size
    )

    if len(frames) == 0:
        return np.empty((0, num_mfcc), dtype=np.float32)

    window = hamming_window(frame_size)

    windowed = apply_window(frames, window)

    spectrum = compute_fft(windowed, fft_size)

    power = power_spectrum(spectrum)

    filters = mel_filterbank(
        sample_rate, fft_size, num_mel_filters
    )

    mel_energies = apply_mel_filterbank(power, filters)

    log_mel = log_compress(mel_energies)

    coefficients = compute_mfcc(log_mel, num_mfcc)

    return coefficients