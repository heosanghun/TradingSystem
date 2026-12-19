from pathlib import Path
import shutil,hashlib,sys,tempfile,zipfile,subprocess
H=Path(__file__).resolve().parent
W=Path('C:/workspace')
report='Rev19_재현성_증류검증보고서.md'
archive='Rev19_재현코드_검증원장.zip'
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/'Rev19';root.mkdir()
    for p in [report,'protocol.json','analysis19.py','check19.py','families19.py','offline.py','depth_rows.csv','freeze.json','study19.py','recover19.py','depth19.py','legacy19.py','timing19.py','search19.py','provenance19.py','dry3.log','forward.log']:
        shutil.copyfile(H/p,root/p)
    shutil.copytree(H/'results',root/'results')
    shutil.copytree(H/'dry',root/'dry')
    (root/'requirements.txt').write_text('numpy==2.5.4\npandas==3.1.1\npyarrow==26.0.1\n')
    (root/'MANIFEST.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(root).as_posix()+'\n' for p in sorted(root.rglob('*')) if p.is_file()),encoding='utf-8')
    with zipfile.ZipFile(W/archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root.parent))
    with zipfile.ZipFile(W/archive) as z:
        assert z.testzip() is None
        z.extractall(Path(tmp)/'test')
    subprocess.run([sys.executable,'-B','check19.py'],cwd=Path(tmp)/'test/Rev19',check=True)
    shutil.copyfile(H/report,W/report)
    print('ZIP VERIFIED',(W/archive).stat().st_size,hashlib.sha256((W/archive).read_bytes()).hexdigest())

