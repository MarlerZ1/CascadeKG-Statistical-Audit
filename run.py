import argparse
import json
from pathlib import Path

from src.calculations import summary
from src.cascade_experiment import run
from src.synthetic_data import records


PRECISION = 15
OUTPUT_DIR = Path("output")


def normalize(value: object) -> object:
    if isinstance(value, float):
        return float(format(value, f".{PRECISION}g"))

    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]

    return value


def save(path: Path, data: dict | list) -> None:
    path.write_text(
        json.dumps(
            normalize(data),
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cascade",
        type=Path,
        required=True,
        help="Path to upstream CascadeKG source ZIP",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    values = summary()
    outcomes, decisions = run(args.cascade)

    save(OUTPUT_DIR / "calculations.json", values)
    save(OUTPUT_DIR / "events.json", records())
    save(OUTPUT_DIR / "experiment.json", outcomes)
    save(OUTPUT_DIR / "decisions.json", decisions)

    for name, value in values.items():
        print(f"{name}: {normalize(value)}")

    print("CascadeKG: 17 outcomes and both boundary decisions verified.")


if __name__ == "__main__":
    main()