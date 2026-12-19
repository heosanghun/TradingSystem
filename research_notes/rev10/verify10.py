"""Read-only verification of the archived study."""
import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
manifest=json.loads((D/'results/manifest.json').read_text())
for n,h in manifest.items():
    if hashlib.sha256((D/n).read_bytes()).hexdigest()!=h:raise ValueError(n)
print('verified',len(manifest),'files')
print((D/'results/verdict.json').read_text())
