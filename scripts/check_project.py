"""Run the Python and firmware host regressions from any working directory."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    subprocess.run([sys.executable, "-m", "pytest", "ml/tests", "-q"], cwd=ROOT, check=True)
    suites = {
        "host": ["firmware/test/host_test.cpp"],
        "buffer": ["firmware/src/utils.cpp", "firmware/src/FeatureExtractor.cpp",
                   "firmware/src/SpeechCoach.cpp", "firmware/test/buffer_test.cpp"],
        "learning": [f"firmware/src/{name}.cpp" for name in
                     ("PersonalAdapter", "PersonalPredictor", "OutcomeMatcher", "SpeechCoach", "CustomFillerDetector")]
                    + ["firmware/test/test_self_learning.cpp"],
        "coaching_gate": ["firmware/test/test_coaching_gate.cpp"],
        "coach_score": ["firmware/test/test_coach_score.cpp"],
        "posture_alert": ["vision_firmware/test/test_posture_alert.cpp"],
        "vision_model": ["vision_firmware/test/test_vision_model.cpp"],
    }
    with tempfile.TemporaryDirectory(prefix="coach-checks-") as directory:
        for name, sources in suites.items():
            binary = str(Path(directory) / name)
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Ifirmware/test/stubs",
                            "-Ifirmware/include", *sources, "-o", binary], cwd=ROOT, check=True)
            subprocess.run([binary], cwd=ROOT, check=True)
            print(f"Passed firmware host suite: {name}", flush=True)


if __name__ == "__main__":
    main()
