#pragma once

#include <cstdint>
#include <cstddef>

#include "MelFilter.h"
#include "AudioConfig.h"

class FeatureExtractor{    
    public:

        void begin();
        void process(const int16_t* samples, size_t count);
        bool ready() const;
        bool copyFeatures(float* destination) const;
        void reset();
        void printFeatureStats() const;

    private:

        void processFrame(const float* frame);
        void appendFeatureVector(const float* features);

        float previousSample_ = 0.0f;
        size_t retainedSamples_ = 0;

        // Fill one frame incrementally; retain its overlap for the next hop.
        float processedSamples_[AudioConfig::FRAME_SIZE];

        // Lookup tables
        float hammingWindow_[AudioConfig::FRAME_SIZE];
        uint16_t reversedBits_[AudioConfig::FFT_SIZE];
        float twiddleReal_[AudioConfig::FFT_SIZE / 2];
        float twiddleImag_[AudioConfig::FFT_SIZE / 2];
        MelFilter melFilters_[AudioConfig::MEL_FILTER_COUNT];
        float melWeights_[AudioConfig::SPECTRUM_SIZE * 2];
        float dctLUT_[AudioConfig::MFCC_COUNT * AudioConfig::MEL_FILTER_COUNT];

        // Intermediate processing buffers
        float fftReal_[AudioConfig::FFT_SIZE];
        float fftImag_[AudioConfig::FFT_SIZE];
        float powerSpectrum_[AudioConfig::SPECTRUM_SIZE];
        float melEnergies_[AudioConfig::MEL_FILTER_COUNT];
        float mfcc_[AudioConfig::MFCC_COUNT];

        // Rolling feature buffer
        float featureBuffer_[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT];

        size_t featureWriteIndex_ = 0;
        size_t featureCount_ = 0;
};
