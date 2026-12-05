# Datasets

Place raw `.wav` audio files inside `ml/datasets/raw/` using one subfolder per class:

ml/datasets/raw/ silence/ # quiet room, background noise, mic rustle speech/ # normal talking with no filler words uh/ # "uh", "ehh", "er", "ah" um/ # "um", "umm", "hmm"

Audio files in `ml/datasets/raw/` are ignored by git (see `.gitignore`).
Clips do not need to be pre-converted to 16 kHz mono; the loader handles resampling and slicing into 1-second `(50, 13)` MFCC windows.
