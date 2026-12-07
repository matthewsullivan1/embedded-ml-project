#include <cstdint>
#include <cstring>
#include <Arduino.h>

#include "FeatureExtractor.h"
#include "AudioConfig.h"
#include "MelFilter.h"
#include "utils.h"

using AudioConfig::SAMPLE_RATE;
using AudioConfig::CAPTURE_SIZE;
using AudioConfig::FRAME_SIZE;
using AudioConfig::HOP_SIZE;
using AudioConfig::FFT_SIZE;
using AudioConfig::SPECTRUM_SIZE;
using AudioConfig::MEL_FILTER_COUNT;
using AudioConfig::MFCC_COUNT;
using AudioConfig::FEATURE_FRAME_COUNT;

void FeatureExtractor::begin(){

    reset();

    generateHammingWindow(hammingWindow_, FRAME_SIZE);
	generateBitReversalLUT(reversedBits_, FFT_SIZE);
	generateTwiddleLUT(twiddleReal_, twiddleImag_, FFT_SIZE);
	generateMelFilterBank(melFilters_, melWeights_);
	generateDctLUT(dctLUT_);
}

void FeatureExtractor::process(const int16_t* samples, size_t count){

    if (!samples || count == 0 || count > CAPTURE_SIZE){
        return;
    }

    size_t offset = 0;
    while (offset < count) {
        const size_t space = FRAME_SIZE - retainedSamples_;
        const size_t remaining = count - offset;
        const size_t take = (remaining < space) ? remaining : space;
        preEmphasis(samples + offset, processedSamples_ + retainedSamples_, take, previousSample_);
        retainedSamples_ += take;
        offset += take;

        if (retainedSamples_ == FRAME_SIZE) {
            processFrame(processedSamples_);
            retainedSamples_ = FRAME_SIZE - HOP_SIZE;
            memmove(processedSamples_, processedSamples_ + HOP_SIZE, retainedSamples_ * sizeof(float));
        }
    }
}

void FeatureExtractor::processFrame(const float* frame) {

    // hamming window 
    applyWindow(frame, hammingWindow_, fftReal_, FRAME_SIZE);

    // Zero pad to 512
    for (size_t i = FRAME_SIZE; i < FFT_SIZE; i++) {
        fftReal_[i] = 0.0f;
    }

    // Initialize imaginary component
    for (size_t i = 0; i < FFT_SIZE; i++) {
        fftImag_[i] = 0.0f;
    }

    // FFT
    bitReversePermutation(fftReal_, fftImag_, reversedBits_, FFT_SIZE);

    fftButterflies(fftReal_, fftImag_, twiddleReal_, twiddleImag_, FFT_SIZE);

    computePowerSpectrum(fftReal_, fftImag_, powerSpectrum_, SPECTRUM_SIZE);

    applyMelFilterBank(powerSpectrum_, melFilters_, melWeights_, melEnergies_);

    logCompress(melEnergies_, MEL_FILTER_COUNT);

    computeMFCC(melEnergies_, dctLUT_, mfcc_);

    appendFeatureVector(mfcc_);
}

void FeatureExtractor::appendFeatureVector(const float* features) {

    memcpy(featureBuffer_[featureWriteIndex_], features, MFCC_COUNT * sizeof(float)
    );

    featureWriteIndex_ =(featureWriteIndex_ + 1) % FEATURE_FRAME_COUNT;

    if (featureCount_ < FEATURE_FRAME_COUNT) {
        featureCount_++;
    }
}


bool FeatureExtractor::ready() const {
    return featureCount_ == FEATURE_FRAME_COUNT;
}

bool FeatureExtractor::copyFeatures(float* destination) const {

    if (!destination || !ready()){
        return false;
    }

    for (size_t i = 0; i < FEATURE_FRAME_COUNT; i++){

        size_t sourceIndex = (featureWriteIndex_ + i) % FEATURE_FRAME_COUNT;

        memcpy(destination + i * MFCC_COUNT, featureBuffer_[sourceIndex], MFCC_COUNT * sizeof(float));
    }

    return true;

}

void FeatureExtractor::reset() {

    previousSample_ = 0.0f;
    retainedSamples_ = 0;

    featureWriteIndex_ = 0;
    featureCount_ = 0;

}

void FeatureExtractor::printFeatureStats() const {

    if (!ready()) {

        Serial.printf(
            "Filling feature buffer: %zu / %zu\n",
            featureCount_,
            FEATURE_FRAME_COUNT
        );

        return;
    }

    size_t invalidCount = 0;

    float minC0 = INFINITY;
    float maxC0 = -INFINITY;

    for (size_t i = 0; i < FEATURE_FRAME_COUNT; i++) {

        for (size_t j = 0; j < MFCC_COUNT; j++) {

            if (!std::isfinite(featureBuffer_[i][j])) {
                invalidCount++;
            }
        }

        minC0 = fminf(minC0, featureBuffer_[i][0]);
        maxC0 = fmaxf(maxC0, featureBuffer_[i][0]);
    }

    Serial.printf(
        "Features: %zu x %zu | Write index: %zu | "
        "Invalid: %zu | C0 range: [%.2f, %.2f]\n",
        featureCount_,
        MFCC_COUNT,
        featureWriteIndex_,
        invalidCount,
        minC0,
        maxC0
    );
}

