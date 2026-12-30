"""Tes bentuk, jumlah kelas dan gradien. Ini bukan pengujian akurasi."""
import os,sys,numpy as np
from bundle import MODELS
from engine import Engine,frame224,device
engine=Engine(os.environ.get('LEAF_SOURCE','weights'))
x=frame224(np.random.default_rng(42).integers(0,256,(210,155,3),dtype=np.uint8))
print('Perangkat PyTorch',device,flush=True)
for key in MODELS:
    engine.classifier(key)
    p=engine.probability(x[None])
    assert p.shape==(1,10) and np.isfinite(p).all() and np.isclose(p.sum(),1.)
    rgb,h,ov,name,prob,valid=engine.explain(key,x)
    assert h.shape==(224,224) and np.isfinite(h).all() and np.isclose(prob,p.max(),atol=1e-4)
    print(key,'OK • 10 kelas + gradien',flush=True)
if len(sys.argv)>1:
    from PIL import Image,ImageOps
    with Image.open(sys.argv[1]) as src:im=ImageOps.exif_transpose(src).convert('RGB')
    for method in ['M3','M4']:
        rows,crops,v,t=engine.run(im,'DINOv2',method)
        print(method,len(rows),'kandidat',v,round(t,2),'s',flush=True)
        if not rows:print('Tidak ada kandidat. SAM belum diuji.')
