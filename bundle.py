"""Validasi arsip eksperimen, tanpa menjalankan load_pair.py dari ZIP."""
from pathlib import Path
import hashlib,json,zipfile,shutil,tempfile,os
MODELS=('MobileNetV2','DINOv2')
LABELS=['Belimbing Wuluh','Jambu Biji','Jeruk Nipis','Kemangi','Lidah Buaya','Nangka','Pandan','Pepaya','Seledri','Sirih']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def validate(root):
    cfg=read(root/'run_config.json')
    if cfg.get('classes')!=LABELS or cfg.get('side')!=224 or cfg.get('margin')!=.08:
        raise ValueError('Gunakan *_model_only.zip dari eksperimen gabungan 10 kelas, 224 px dan margin 0,08.')
    for k in MODELS:
        d=root/k/'model_terpilih'
        meta=read(root/k/'selection.json')
        if meta['split']!=cfg['split'] or read(d/'classes.json')!=LABELS:raise ValueError('Split atau urutan label berbeda.')
        names={'classes.json'}|({'MobileNetV2_best.keras'} if k==MODELS[0] else {'head.pt','config.json','preprocessor_config.json','model.safetensors'})
        if not names.issubset(meta['files']):raise ValueError('Komponen hilang untuk '+k)
        for name,h in meta['files'].items():
            if Path(name).name!=name or sha(d/name)!=h:raise ValueError('Checksum berbeda untuk '+name)
    return cfg

def unpack(source):
    src=Path(source)
    if src.is_dir() and (src/'parts.json').exists():
        info=read(src/'parts.json')
        target=Path(tempfile.gettempdir())/('leaf_'+info['sha'][:16]+'.zip')
        if not target.exists() or sha(target)!=info['sha']:
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
                for i in range(info['count']):
                    with (src/f'part_{i:03d}.bin').open('rb') as r:shutil.copyfileobj(r,f)
            if sha(f.name)!=info['sha']:raise ValueError('Gabungan bagian ZIP tidak lengkap.')
            os.replace(f.name,target)
        src=target
    if src.is_dir():
        validate(src)
        return src
    target=Path(tempfile.gettempdir())/('ihld_'+sha(src)[:24])
    if not (target/'ready').exists():
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(src) as z:
            if sum(f.file_size for f in z.infolist())>700*1024**2:raise ValueError('Pilih model_only, bukan ZIP lengkap.')
            for member in z.infolist():
                path=Path(member.filename)
                if member.is_dir() or not path.parts:continue
                if path.parts[0] not in MODELS and member.filename!='run_config.json':continue
                if path.is_absolute() or '..' in path.parts:raise ValueError('Path tidak valid')
                z.extract(member,target)
        validate(target)
        (target/'ready').touch()
    else:validate(target)
    return target

def prepare(source,directory):
    root=unpack(source)
    dest=Path(directory)
    dest.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as t:
        zpath=Path(t)/'model.zip'
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_STORED) as z:
            z.write(root/'run_config.json','run_config.json')
            for k in MODELS:
                p=root/k/'selection.json'
                z.write(p,p.relative_to(root))
                for name in read(p)['files']:
                    f=root/k/'model_terpilih'/name
                    z.write(f,f.relative_to(root))
        n=0
        with zpath.open('rb') as f:
            while chunk:=f.read(18*1024**2):
                (dest/f'part_{n:03d}.bin').write_bytes(chunk)
                n+=1
        (dest/'parts.json').write_text(json.dumps(dict(count=n,sha=sha(zpath))))
    unpack(dest)
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        prepare(
            sys.argv[1],
            Path(__file__).parent / "weights"
        )
    else:
        print("Weights sudah tersedia. Jalankan app.py.")
