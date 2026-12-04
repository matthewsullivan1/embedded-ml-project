import argparse
from pathlib import Path

import sounddevice as sd
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=10.0)

    args = parser.parse_args()

    # pull directly from /configs/audio.json
    sample_rate = 16000

    args.output.parent.mkdir(parents=True, exist_ok=True)

    input("Press Enter to start recording...")
    print("Recording...")

    samples = sd.rec(
        int(args.duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    sf.write(
        args.output,
        samples,
        sample_rate,
        subtype="PCM_16"
    )

    print(f"Recording saved to {args.output}")


if __name__ == "__main__":
    main()