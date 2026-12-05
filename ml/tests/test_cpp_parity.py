import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from preprocessing.features import extract_features

ML_DIR = Path(__file__).resolve().parent.parent
FIRMWARE_DIR = ML_DIR.parent / "firmware"

HARNESS_CPP = r"""
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "AudioConfig.h"
#include "utils.h"

int main(int argc, char** argv) {
    using namespace AudioConfig;
    int16_t samples[16160];
    FILE* fp = fopen(argv[1], "rb");
    if (!fp) return 1;
    size_t nread = fread(samples, sizeof(int16_t), 16160, fp);
    fclose(fp);
    if (nread != 16160) return 2;

    float processed[16160];
    float prev = 0.0f;
    preEmphasis(samples, processed, 16160, prev);

    float hamming[FRAME_SIZE];
    uint16_t revBits[FFT_SIZE];
    float twReal[FFT_SIZE / 2], twImag[FFT_SIZE / 2];
    MelFilter melFilters[MEL_FILTER_COUNT];
    float melWeights[SPECTRUM_SIZE * 2];
    float dctLUT[MFCC_COUNT * MEL_FILTER_COUNT];

    generateHammingWindow(hamming, FRAME_SIZE);
    generateBitReversalLUT(revBits, FFT_SIZE);
    generateTwiddleLUT(twReal, twImag, FFT_SIZE);
    generateMelFilterBank(melFilters, melWeights);
    generateDctLUT(dctLUT);

    float windowed[FFT_SIZE], fftImag[FFT_SIZE], power[SPECTRUM_SIZE];
    float melE[MEL_FILTER_COUNT], mfcc[MFCC_COUNT];
    float out[FEATURE_FRAME_COUNT][MFCC_COUNT];
    size_t frameIdx = 0;

    for (size_t offset = 0; offset + FRAME_SIZE <= 16160 && frameIdx < FEATURE_FRAME_COUNT; offset += HOP_SIZE) {
        applyWindow(processed + offset, hamming, windowed, FRAME_SIZE);
        for (size_t i = FRAME_SIZE; i < FFT_SIZE; i++) windowed[i] = 0.0f;
        for (size_t i = 0; i < FFT_SIZE; i++) fftImag[i] = 0.0f;
        bitReversePermutation(windowed, fftImag, revBits, FFT_SIZE);
        fftButterflies(windowed, fftImag, twReal, twImag, FFT_SIZE);
        computePowerSpectrum(windowed, fftImag, power, SPECTRUM_SIZE);
        applyMelFilterBank(power, melFilters, melWeights, melE);
        logCompress(melE, MEL_FILTER_COUNT);
        computeMFCC(melE, dctLUT, mfcc);
        memcpy(out[frameIdx], mfcc, sizeof(mfcc));
        frameIdx++;
    }

    FILE* outFp = fopen(argv[2], "wb");
    fwrite(out, sizeof(float), FEATURE_FRAME_COUNT * MFCC_COUNT, outFp);
    fclose(outFp);
    return 0;
}
"""


@pytest.mark.skipif(
    shutil.which("clang++") is None and shutil.which("g++") is None,
    reason="No host C++ compiler available",
)
def test_cpp_and_python_mfcc_parity(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    harness_src = tmp_path / "harness.cpp"
    harness_bin = tmp_path / "harness"
    pcm_path = tmp_path / "clip.pcm"
    out_path = tmp_path / "cpp_mfcc.bin"

    harness_src.write_text(HARNESS_CPP, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-I{FIRMWARE_DIR / 'include'}",
            str(harness_src),
            str(FIRMWARE_DIR / "src" / "utils.cpp"),
            "-o",
            str(harness_bin),
        ],
        check=True,
    )

    rng = np.random.default_rng(42)
    samples = rng.integers(-25000, 25000, size=16160, dtype=np.int16)
    samples.tofile(pcm_path)

    subprocess.run([str(harness_bin), str(pcm_path), str(out_path)], check=True)
    cpp_mfcc = np.fromfile(out_path, dtype=np.float32).reshape(50, 13)
    py_mfcc = extract_features(samples)

    np.testing.assert_allclose(cpp_mfcc, py_mfcc, atol=1e-3, rtol=1e-4)
