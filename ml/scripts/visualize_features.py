import argparse
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

from scipy.signal import resample_poly
from math import gcd

from preprocessing.features import (
    normalize,
    preemphasis,
    frame_audio,
    hamming_window,
    apply_window,
    compute_fft,
    power_spectrum,
    mel_filterbank,
    apply_mel_filterbank,
    log_compress,
    compute_mfcc
)


def load_audio(path, target_rate=16000):
    samples, sample_rate = sf.read(
        path, dtype="float32"
    )

    # Convert stereo to mono
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)

    # Resample if necessary
    if sample_rate != target_rate:
        divisor = gcd(sample_rate, target_rate)

        samples = resample_poly(
            samples,
            target_rate // divisor,
            sample_rate // divisor
        )

    # Convert to the same PCM format used by the ESP32 microphone
    samples = np.clip(
        np.round(samples * 32768.0),
        -32768,
        32767
    ).astype(np.int16)

    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    args = parser.parse_args()

    sample_rate = 16000
    frame_size = 480
    hop_size = 320
    fft_size = 512

    samples = load_audio(args.audio)

    normalized = normalize(samples)
    emphasized, _ = preemphasis(normalized)

    frames = frame_audio(
        emphasized, frame_size, hop_size
    )

    if len(frames) == 0:
        raise ValueError("Audio is shorter than one frame")

    windowed = apply_window(
        frames, hamming_window(frame_size)
    )

    spectrum = compute_fft(windowed, fft_size)
    power = power_spectrum(spectrum)

    filters = mel_filterbank()
    mel = apply_mel_filterbank(power, filters)

    log_mel = log_compress(mel)
    mfcc = compute_mfcc(log_mel)

    print(f"Audio duration: {len(samples) / sample_rate:.2f}s")
    print(f"PCM shape: {samples.shape}")
    print(f"Frames shape: {frames.shape}")
    print(f"Power spectrum shape: {power.shape}")
    print(f"Mel energies shape: {mel.shape}")
    print(f"MFCC shape: {mfcc.shape}")
    print(f"Invalid MFCC values: {np.sum(~np.isfinite(mfcc))}")

    # Time axes
    time = np.arange(len(samples)) / sample_rate

    frame_times = (
        np.arange(len(frames)) * hop_size
        + frame_size / 2
    ) / sample_rate

    frequencies = np.fft.rfftfreq(
        fft_size, d=1 / sample_rate
    )

    fig, axes = plt.subplots(
        5, 1, figsize=(14, 12), sharex=True
    )

    axes[0].plot(time, normalized)
    axes[0].set_title("Normalized PCM")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(time, emphasized)
    axes[1].set_title("Pre-emphasized PCM")
    axes[1].set_ylabel("Amplitude")

    im = axes[2].pcolormesh(
        frame_times,
        frequencies,
        10 * np.log10(np.maximum(power.T, 1e-10)),
        shading="auto",
        cmap="magma"
    )

    axes[2].set_title("Power Spectrogram")
    axes[2].set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axes[2], label="dB")

    im = axes[3].pcolormesh(
        frame_times,
        np.arange(40),
        log_mel.T,
        shading="auto",
        cmap="magma"
    )

    axes[3].set_title("Log-Mel Spectrogram")
    axes[3].set_ylabel("Mel Band")
    fig.colorbar(im, ax=axes[3])

    im = axes[4].pcolormesh(
        frame_times,
        np.arange(13),
        mfcc.T,
        shading="auto",
        cmap="viridis"
    )

    axes[4].set_title("MFCC Features")
    axes[4].set_ylabel("Coefficient")
    axes[4].set_xlabel("Time (seconds)")
    fig.colorbar(im, ax=axes[4])

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()