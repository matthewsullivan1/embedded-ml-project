#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "FeatureExtractor.h"
#include "SpeechCoach.h"
#include "utils.h"

using namespace AudioConfig;

static void testFeatures(bool trace) {
    std::vector<int16_t> pcm(96000);
    uint32_t rng = 42;
    for (auto& sample : pcm) {
        rng = rng * 1664525u + 1013904223u;
        sample = static_cast<int16_t>(rng >> 16);
    }

    // Independent batch DSP reference: the final chronological 50 frames.
    std::vector<float> emphasized(pcm.size());
    float previous = 0;
    preEmphasis(pcm.data(), emphasized.data(), pcm.size(), previous);
    float window[FRAME_SIZE], real[FFT_SIZE], imag[FFT_SIZE];
    uint16_t reverse[FFT_SIZE];
    float twReal[FFT_SIZE / 2], twImag[FFT_SIZE / 2];
    MelFilter filters[MEL_FILTER_COUNT];
    float weights[SPECTRUM_SIZE * 2], dct[MFCC_COUNT * MEL_FILTER_COUNT];
    float power[SPECTRUM_SIZE], mel[MEL_FILTER_COUNT];
    float expected[FEATURE_SIZE], actual[FEATURE_SIZE];
    generateHammingWindow(window, FRAME_SIZE);
    generateBitReversalLUT(reverse, FFT_SIZE);
    generateTwiddleLUT(twReal, twImag, FFT_SIZE);
    generateMelFilterBank(filters, weights);
    generateDctLUT(dct);
    const size_t frames = (pcm.size() - FRAME_SIZE) / HOP_SIZE + 1;
    for (size_t frame = frames - FEATURE_FRAME_COUNT; frame < frames; ++frame) {
        applyWindow(emphasized.data() + frame * HOP_SIZE, window, real, FRAME_SIZE);
        std::fill(real + FRAME_SIZE, real + FFT_SIZE, 0.0f);
        std::fill(imag, imag + FFT_SIZE, 0.0f);
        bitReversePermutation(real, imag, reverse, FFT_SIZE);
        fftButterflies(real, imag, twReal, twImag, FFT_SIZE);
        computePowerSpectrum(real, imag, power, SPECTRUM_SIZE);
        applyMelFilterBank(power, filters, weights, mel);
        logCompress(mel, MEL_FILTER_COUNT);
        computeMFCC(mel, dct, expected + (frame - (frames - FEATURE_FRAME_COUNT)) * MFCC_COUNT);
    }

    for (size_t chunk : {size_t(1), size_t(159), HOP_SIZE, FRAME_SIZE, size_t(799), CAPTURE_SIZE}) {
        FeatureExtractor extractor;
        extractor.begin();
        assert(!extractor.ready());
        assert(!extractor.copyFeatures(actual));
        for (size_t offset = 0; offset < pcm.size();) {
            const size_t count = std::min(chunk, pcm.size() - offset);
            extractor.process(pcm.data() + offset, count);
            offset += count;
            assert(extractor.ready() == (offset >= FRAME_SIZE + (FEATURE_FRAME_COUNT - 1) * HOP_SIZE));
        }
        assert(extractor.copyFeatures(actual));
        for (size_t i = 0; i < FEATURE_SIZE; ++i) {
            assert(std::isfinite(actual[i]));
            assert(std::fabs(expected[i] - actual[i]) < 0.001f);
            if (trace) std::printf("%a\n", static_cast<double>(actual[i]));
        }
        extractor.process(nullptr, 1);
        extractor.process(pcm.data(), 0);
        extractor.process(pcm.data(), CAPTURE_SIZE + 1);
        float unchanged[FEATURE_SIZE];
        assert(extractor.copyFeatures(unchanged));
        assert(std::memcmp(actual, unchanged, sizeof(actual)) == 0);
        extractor.reset();
        assert(!extractor.copyFeatures(actual));
        // Reset must discard both the retained overlap and pre-emphasis history.
        for (size_t offset = 0; offset < pcm.size();) {
            const size_t count = std::min(chunk, pcm.size() - offset);
            extractor.process(pcm.data() + offset, count);
            offset += count;
        }
        assert(extractor.copyFeatures(actual));
        assert(std::memcmp(actual, unchanged, sizeof(actual)) == 0);
    }
}

static void testCoach(bool trace) {
    SpeechCoach coach;
    float features[FEATURE_FRAME_COUNT][MFCC_COUNT] = {};
    const float speech[] = {0.1f, 0.8f, 0.05f, 0.05f};
    const float silence[] = {0.95f, 0.03f, 0.01f, 0.01f};
    const float uh[] = {0.01f, 0.02f, 0.96f, 0.01f};
    coach.reset();
    auto snap = coach.update(features, silence, 0, true, 0.24f);
    assert(snap.fluencyScore == 100 && snap.uhEvents60s == 0);
    snap = coach.update(features, speech, 0, true, 0.24f);
    snap = coach.update(features, uh, 0, true, 0.24f);
    assert(snap.newFillerEvent && snap.uhEvents60s == 1);
    for (size_t i = 0; i < SpeechCoach::kWindowSteps; ++i)
        snap = coach.update(features, speech, 0, true, 0.24f);
    assert(snap.uhEvents60s == 0 && snap.windowSeconds == 60);

    // Exercise both risk paths, ring wraparound, resets, and the steady-speech threshold.
    uint32_t rng = 17;
    for (size_t step = 0; step < 1500; ++step) {
        if (step == 0 || step == 777) coach.reset();
        float probs[4], sum = 0;
        for (float& p : probs) {
            rng = rng * 1664525u + 1013904223u;
            p = static_cast<float>((rng >> 16) % 1000);
            sum += p;
        }
        for (float& p : probs) p /= sum;
        if (step % 7 == 0) {
            probs[1] = (step % 14 == 0) ? 0.65f : 0.64999f;
            probs[0] = 1.0f - probs[1];
            probs[2] = probs[3] = 0;
        }
        if (step % 100 < 15) std::memcpy(probs, silence, sizeof(probs));
        for (size_t t = 0; t < FEATURE_FRAME_COUNT; ++t)
            for (size_t c = 0; c < MFCC_COUNT; ++c)
                features[t][c] = std::sin(static_cast<float>(step + t * 3 + c)) * (step % 80);
        snap = coach.update(features, probs, (step % 10) * 0.1f, step % 2 == 0, 0.24f);
        assert(std::isfinite(snap.fluencyScore));
        assert(snap.fluencyScore >= 0 && snap.fluencyScore <= 100);
        if (trace) {
            std::printf("%u %u %u %u %u %u %u %u %s\n", snap.labelIdx,
                snap.newFillerEvent, snap.earlyWarning, snap.longPauseActive,
                snap.uhEvents60s, snap.umEvents60s, snap.awkwardPauses60s,
                snap.earlyWarnings60s, snap.deliveryTag);
            for (float value : {snap.confidence, snap.energyC0, snap.spectralFlux,
                    snap.rawPreFillerProb, snap.hesitationRisk, snap.silenceStreakSec,
                    snap.windowSeconds, snap.fillersPerMin, snap.expressivenessScore,
                    snap.fluencyScore})
                std::printf("%a\n", static_cast<double>(value));
        }
    }
}

int main(int argc, char**) {
    testFeatures(argc > 1);
    testCoach(argc > 1);
    std::fprintf(stderr, "Buffer tests passed. FeatureExtractor=%zu SpeechCoach=%zu bytes (host).\n",
                 sizeof(FeatureExtractor), sizeof(SpeechCoach));
}
