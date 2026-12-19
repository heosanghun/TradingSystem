"""Stage pinned local sources after verifying file identity and schema."""
from pathlib import Path
import shutil
import tempfile
import pyarrow.parquet as pq
from free_market import RAW, sha
from local_input import INBOX

SOURCES = {
    "2026-10-07.parquet": ("depth", "95c9d7e730e5c95b168d54856145939a484d8e542374c046b9e760d1d050d344"),
    "2026-09-27 (1).parquet": ("snapshots", "9ab5a6e710fb4bcfaf9f2ed3d59b19e6aeb60d4e492445190c2d121292c814f1"),
    "2026-09-29 (1).parquet": ("snapshots", "a6c4cbc199ba674cb8b82449a3897a8ee7cf53f02d53f653148b0c58880bbe4e"),
}

def stage():
    for name,(kind,digest) in SOURCES.items():
        source=INBOX/name
        dest=RAW/kind/(name[:10]+'.parquet')
        if dest.exists():
            if sha(dest)!=digest:
                raise ValueError('existing source conflict '+name)
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            p=Path(tmp)/dest.name
            shutil.copyfile(source,p)
            if sha(p)!=digest or ('first_update_id' in pq.ParquetFile(p).schema.names)!=(kind=='depth'):
                raise ValueError(name)
            p.rename(dest)
            print('verified',name,digest)

if __name__=='__main__':
    stage()
