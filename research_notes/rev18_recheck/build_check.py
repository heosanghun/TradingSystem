from pathlib import Path
import pandas as pd,hashlib,shutil,zipfile,sys,tempfile,subprocess
H=Path(__file__).resolve().parent;out=Path('C:/workspace')
report='Rev18_1_재검증보고서.md'
dst=out/'Rev18_1_교차검증자료.zip'
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)/'rev18_1';d.mkdir()
    for file in ['attribute18.py','design.json','design.sha256','inputs.json','bands.json','bridge.csv','monthly.csv',
        'bands_check.py','months_check.py','verify_portable.py','p_paths.parquet','bands.csv','p_inventory.csv','rev7_inventory.csv','other_inventory.csv',
        'match17.csv','match18.csv','bridge_weights.parquet','bridge_paths.parquet','published.csv',report]:
        shutil.copyfile(H/file,d/file)
    shutil.copytree(H/'results',d/'results')
    src=d/'local_only';src.mkdir()
    for name in ['independent18.py','verify18.py','legacy18.py','grid18.py','rerun17.py','compare.py','bridge.py','inventory.py']:
        shutil.copyfile(H/name,src/name)
    for name in ['rerun17.log','verify18.log','independent18.log','legacy18.log','examiner.log']:
        shutil.copyfile(H/name,src/name)
    for name in ['results/evidence.csv','SHA256SUMS']:
        shutil.copyfile(H.parent/'rev18'/name,src/Path(name).name)
    for sample in ['paper','check','extra','proxy','nov']:
        shutil.copyfile(H/'repeat17'/sample/'summary.csv',src/(sample+'_summary17.csv'))
    (d/'requirements.txt').write_text('numpy==2.5.4\npandas==3.1.1\npyarrow==26.0.1\n')
    (d/'MANIFEST.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(d).as_posix()+'\n' for p in sorted(d.rglob('*')) if p.is_file()),encoding='utf-8')
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(d.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(d.parent))
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        z.extractall(Path(tmp)/'test')
    subprocess.run([sys.executable,'-B','verify_portable.py'],cwd=Path(tmp)/'test/rev18_1',check=True)
    shutil.copyfile(H/report,out/report)
    print(dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())

