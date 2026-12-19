from pathlib import Path
import tempfile,zipfile,sys,shutil,subprocess,hashlib
H=Path(__file__).resolve().parent;W=Path('C:/workspace')
md='Rev20_거래비용_증류_전향검증.md';dst=W/'Rev20_코드_학습모델_검증원장.zip'
with tempfile.TemporaryDirectory() as t:
    d=Path(t)/'Rev20';d.mkdir()
    for file in [md,'lock.json','protocol.json','status.json','cycles.jsonl','collection_test.log','probe.log','dry.log','run.log','train.log','cost.log','depth_summary.csv','depth_rows.csv',*[p.name for p in H.glob('*.py') if p.name!='pack20.py']]:
        shutil.copyfile(H/file,d/file)
    shutil.copytree(H/'results',d/'results')
    (d/'requirements.txt').write_text('numpy==2.5.4\npandas==3.1.1\npyarrow==26.0.1\n')
    (d/'MANIFEST.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(d).as_posix()+'\n' for p in sorted(d.rglob('*')) if p.is_file()),encoding='utf8')
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(d.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(d.parent))
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        z.extractall(Path(t)/'test')
        print(len(z.namelist()),'files')
    subprocess.run([sys.executable,'-B','verify20.py'],check=True,cwd=Path(t)/'test/Rev20')
    shutil.copyfile(H/md,W/md)
    print(dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())

