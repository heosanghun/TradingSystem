"""Local landing directory shared by the importers. Never use filename suffixes as timestamps."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
INBOX = Path(os.environ.get("TS_DATA_DIR", ROOT.parent / "data/data_01")).expanduser().resolve()
