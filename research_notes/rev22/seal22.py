from market22 import *
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    files=[*H.glob('*.py'),*H.glob('*.ps1'),H/'protocol.json',H.parent/'rev21/seal.json',H.parent/'rev21/forward21.py']
    assert sha(H.parent/'rev21/seal.json')=='edccbd2dc629aaa1dd32c904c9df72664dbf9e7c92a451188e991353761951d8'
    assert not (R/'new').exists() and not (R/'new_opening').exists()
    files.extend(p for p in R.rglob('*') if p.is_file())
    files.extend(cache(a) for a in ASSETS+AUX)
    cnt=0
    for a in ASSETS:
        for m in months():
            z=H/'archives'/f'{a}USDT-1h-{m}.zip';sig=z.with_suffix('.json')
            assert sha(z)==json.loads(sig.read_text())['sha256']
            files.extend([z,sig]);cnt+=1
    assert cnt==280
    hashes={os.path.relpath(p,H).replace('\\','/'):sha(p) for p in sorted(set(files))}
    with (H/'seal.json').open('x') as f:json.dump(hashes,f,indent=2)
    print('Locked',len(hashes),sha(H/'seal.json'))

