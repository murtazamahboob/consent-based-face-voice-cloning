"""Run the bundled end-to-end demo (fictional subject "Amina Raza").

Usage, from the project root after ``pip install -e .``:

    python examples/demo.py            # demo in ./demo-data
    python examples/demo.py --benchmark

The demo enrols Amina with a signed consent record, generates a calm
English twin clip and an energetic Spanish twin clip, verifies the first
clip, and prints the blueprint §5.4 quality gates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clonestudio.demo import run_benchmark, run_demo  # noqa: E402
from clonestudio.studio import Studio  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="demo-data")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    studio = Studio(args.data)
    if args.benchmark:
        return run_benchmark(studio)
    return run_demo(studio)


if __name__ == "__main__":
    raise SystemExit(main())
