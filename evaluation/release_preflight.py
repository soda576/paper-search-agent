import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--asta-inspect", type=Path, required=True)
    parser.add_argument("--asta-validation", type=Path, required=True)
    parser.add_argument("--pasa-auto-dev", type=Path, required=True)
    args = parser.parse_args()

    key_text = (
        args.key_file.read_text(errors="ignore").casefold()
        if args.key_file.is_file()
        else ""
    )
    required_sections = (
        "asta",
        "openalex",
        "semantic",
        "serper",
        "deepseek",
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = {
        "schema_version": 1,
        "git_head": head,
        "key_file_present": args.key_file.is_file(),
        "key_sections_present": {
            name: name in key_text for name in required_sections
        },
        "asta_inspect_present": args.asta_inspect.is_file(),
        "asta_validation_present": args.asta_validation.is_file(),
        "asta_validation_sha256": (
            hashlib.sha256(args.asta_validation.read_bytes()).hexdigest()
            if args.asta_validation.is_file()
            else None
        ),
        "pasa_auto_dev_present": args.pasa_auto_dev.is_file(),
        "ready_for_full_validation_confirmation": (
            args.key_file.is_file()
            and all(name in key_text for name in required_sections)
            and args.asta_inspect.is_file()
            and args.asta_validation.is_file()
            and args.pasa_auto_dev.is_file()
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
