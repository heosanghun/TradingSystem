from pathlib import Path
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ts.rev3.pipeline import main

if __name__ == "__main__":
    main(10)
