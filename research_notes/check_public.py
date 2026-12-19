"""Offline Rev20 smoke checks. Run in a separate Python process."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
REV = ROOT / "rev20"


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical assertions")
    manifest = json.loads((REV / "lock.json").read_text(encoding="utf-8-sig"))
    source = {key: digest for key, digest in manifest.items()
              if key.endswith((".py", ".json"))}
    if not {"student20.py", "stats20.py", "protocol.json"} <= source.keys():
        raise ValueError("Incomplete source manifest")
    for key, digest in source.items():
        path = (REV / key).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source mismatch: {key}")
    sys.path.insert(0, str(REV))
    import student20
    import stats20
    import numpy as np
    student20.test_gradient()
    np.testing.assert_allclose(stats20.holm([.04, .01, .2, .04]), [.12, .04, .2, .12])
    np.testing.assert_allclose(stats20.holm([.9, .8]), [1., 1.])
    print(f"PASS: {len(source)} source/config hashes, cost gradient and Holm adjustment")
    print(f"Out of scope: {len(manifest)-len(source)} local inputs and results")


if __name__ == "__main__":
    main()
