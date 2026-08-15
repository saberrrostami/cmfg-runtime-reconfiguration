from pathlib import Path
import hashlib,csv
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'MANIFEST_SHA256_V20.csv'
exclude={OUT.resolve()}
rows=[]
for p in sorted(ROOT.rglob('*')):
    if not p.is_file() or p.resolve() in exclude: continue
    if any(part in {'__pycache__','.pytest_cache'} for part in p.parts): continue
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    rows.append((p.relative_to(ROOT).as_posix(),p.stat().st_size,h.hexdigest()))
with OUT.open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['relative_path','size_bytes','sha256']);w.writerows(rows)
print(f'Wrote {len(rows)} manifest entries to {OUT.name}')
