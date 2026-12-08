"""Evaluate a frozen vision export on fresh, disjoint recording sessions."""

import argparse
import hashlib
import json
from pathlib import Path

from .train_vision import evaluate_int8, load_sessions, session_preprocessing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("ml/datasets/vision"))
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training = json.loads((args.model.parent / "report.json").read_text())
    used = set(training["train_sessions"]) | set(training["validation_sessions"])
    if used & set(args.test):
        parser.error("Test recordings must not overlap training or validation sessions")
    encoded = args.model.read_bytes()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    if fingerprint != training.get("model_sha256"):
        parser.error("Model does not match its training report")
    preprocessing = session_preprocessing(args.data, args.test)
    if preprocessing != training.get("preprocessing"):
        parser.error("Test camera preprocessing does not match the training export")
    images, labels = load_sessions(args.data, args.test)
    result = evaluate_int8(encoded, images, labels)
    result.update(model_sha256=fingerprint, preprocessing=preprocessing, labels=training["labels"], test_sessions=args.test,
                  scope="Fresh recordings; see dataset provenance for participant overlap")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
