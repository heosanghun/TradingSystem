import collect20 as c
from pathlib import Path
import tempfile,sys
def tests():
    assert c.month_add('2026-12',1)=='2027-01' and c.month_add('2026-12',-13)=='2025-11'
    with tempfile.TemporaryDirectory(dir=c.H) as t:
        d=Path(t)
        for k in c.kinds:
            m='2026-11';old=c.OLD/f'{k}-{m}.zip';digest=old.with_suffix('.sha256').read_text().strip()
            c.verify(old,k,m,digest)
            if 'online' in sys.argv:
                if c.checksum(k,m)!=digest:raise RuntimeError('published checksum differs from archive')
        a=c.fetch('spot','2026-11','online' not in sys.argv,root=d)
        assert a==(c.OLD/'spot-2026-11.sha256').read_text().strip()
        assert c.fetch('spot','2026-11',True,root=d)==a
        (d/'spot-2026-11.zip').write_bytes(b'broken')
        try:c.fetch('spot','2026-11',True,root=d)
        except ValueError:pass
        else:raise AssertionError('corruption accepted')
        try:c.public('spot',c.utc().strftime('%Y-%m'),True)
        except ValueError:pass
        else:raise AssertionError('unclosed accepted')
    print('PASS: 5 monthly archives, repeat, corrupt and unclosed data. online=', 'online' in sys.argv)
if __name__=='__main__':tests()

