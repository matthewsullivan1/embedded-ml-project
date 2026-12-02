#include "utils.h"
#include "AudioConfig.h"

/*
Pre-processing 

- pre emphasis to amplify hi freq 
- framing 
- windowing
- fourier transform
- mel filter banks 
- mean normalized MFCC
*/



// Pre emphasis 
// samples[n] = samples[n] - alpha * samples[n-1]
// Operate over array or inidividual samples?


// Normalize PCM audio values from samples over [-1,1], perform pre-emphasis, write to float array 
void preEmphasis(const int16_t* samples, float* output, size_t len, float& previousSample){

    // len should always be AudioConfig::CAPTURE_SIZE

    for(size_t i = 1; i < len; i++){
        float current = samples[i] / 32768.0f;

        output[i] = current - AudioConfig::alpha * previousSample;
    }


}
