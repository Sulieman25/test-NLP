import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pipeline import DEFAULT_FROZEN_PATH, fetch_latest_samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture a frozen set of 20 Firefox Bugzilla reports."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_FROZEN_PATH)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing frozen_samples.json file.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise SystemExit(
            f"{args.output} already exists. Refusing to overwrite "
            "(pass --overwrite if intentional)."
        )

    samples = fetch_latest_samples()
    if len(samples) != 20:
        print(f"Warning: expected 20 samples, got {len(samples)}.")

    frozen_items = [
        {"name": f"sample-{idx}", **sample}
        for idx, sample in enumerate(samples, start=1)
    ]

    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "samples": frozen_items,
    }
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    counts = Counter(item["type"] for item in frozen_items)
    print(f"Saved {len(frozen_items)} frozen samples to {args.output}")
    print("Class breakdown:", dict(counts))


if __name__ == "__main__":
    main()
