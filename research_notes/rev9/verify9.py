"""Check saved outputs without rewriting the evidence."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parent
R=D/'results'
m=json.loads((R/'manifest.json').read_text())
for name,digest in m.items():
    if hashlib.sha256((D/name).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('changed '+name)
print('Verified',len(m),'files')
print((R/'decision.json').read_text())
