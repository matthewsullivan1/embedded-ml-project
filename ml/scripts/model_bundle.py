"""Build/install a local offline model bundle verified against the tracked manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "ml/model_manifest.json"


def verify_bytes(raw, spec):
    if len(raw) != spec["bytes"] or hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"Model bundle checksum mismatch: {spec['path']}")


def installed_errors(include_pose=True):
    manifest = json.loads(MANIFEST.read_text())
    errors = []
    for spec in manifest["files"]:
        if not include_pose and spec["role"] == "companion_pose":
            continue
        try:
            verify_bytes((ROOT / spec["path"]).read_bytes(), spec)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path)
    mode.add_argument("--install", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if args.install:
        # Validate the entire archive before replacing any installed file.
        with zipfile.ZipFile(args.install) as archive:
            expected = {s["path"] for s in manifest["files"]} | {"manifest.json"}
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != expected:
                parser.error("Unexpected or duplicate bundle entries")
            if archive.getinfo("manifest.json").file_size > 65536:
                parser.error("Invalid bundle manifest size")
            if json.loads(archive.read("manifest.json")) != manifest:
                parser.error("Bundle version does not match this checkout's pinned manifest")
            payload = []
            for spec in manifest["files"]:
                if archive.getinfo(spec["path"]).file_size != spec["bytes"]:
                    parser.error("Invalid model size")
                raw = archive.read(spec["path"])
                verify_bytes(raw, spec)
                payload.append((ROOT / spec["path"], raw))
        for path, raw in payload:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".installing")
            temporary.write_bytes(raw)
            temporary.replace(path)
    else:
        errors = installed_errors()
        if errors:
            parser.error("\n".join(errors) + "\nInstall the matching offline bundle first.")
        if args.build:
            args.build.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(args.build, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json", json.dumps(manifest, indent=2))
                for spec in manifest["files"]:
                    archive.write(ROOT / spec["path"], spec["path"])
    print(f"Verified model bundle {manifest['version']}. Camera CNN: {manifest['vision_preprocessing']}.")


if __name__ == "__main__":
    main()
