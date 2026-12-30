"""Inferensi klasifikasi daun. Bobot hanya dari pemilik aplikasi."""
import os,math,gc,threading,time,shutil,logging
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from bundle import LABELS as CLASSES,read,sha,unpack
import torch
from torch import nn
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type=='cpu':torch.set_num_threads(2)
SIDE=224
MARGIN=.08
SAM_PATH=os.getenv('SAM_PATH') or None
config={'dropout':.25}
DINO_SOURCE='IDEA-Research/grounding-dino-tiny'
PROMPT='a single leaf.'
DET_THRESHOLD=.23
NMS_IOU=.60
class DINOv2Leaf(nn.Module):
    def __init__(self,backbone,proc):
        super().__init__()
        self.vit=backbone
        self.head=nn.Sequential(nn.Dropout(config['dropout']),nn.Linear(backbone.config.hidden_size,len(CLASSES)))
        self.register_buffer('mean',torch.tensor(proc.image_mean,dtype=torch.float32).view(1,3,1,1))
        self.register_buffer('std',torch.tensor(proc.image_std,dtype=torch.float32).view(1,3,1,1))
    def forward(self,x):
        rgb=x.permute(0,3,1,2).float()/255.
        tokens=self.vit(pixel_values=(rgb-self.mean)/self.std).last_hidden_state
        return self.head(tokens[:,0])
import cv2
import urllib.request,urllib.error
cfg=dict(min_aspect=1.15,min_iou=.35,min_fraction=.10,min_inside=.70)
def iou(box,others):
    box=np.asarray(box,float).reshape(4)
    b=np.asarray(others,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(box[2:],b[:,2:])-np.maximum(box[:2],b[:,:2])).prod(1)
    return inter/np.maximum(1e-8,np.prod(box[2:]-box[:2])+np.prod(b[:,2:]-b[:,:2],axis=1)-inter)

def detector():
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
    proc=AutoProcessor.from_pretrained(DINO_SOURCE)
    det=AutoModelForZeroShotObjectDetection.from_pretrained(DINO_SOURCE).to(device).eval()
    @torch.inference_mode()
    def locate(im):
        w,h=im.size
        inputs=proc(images=im,text=PROMPT,return_tensors='pt').to(device)
        ans=det(**inputs)
        scores=ans.logits[0].sigmoid().amax(-1).float().cpu().numpy()
        xy=ans.pred_boxes[0].float().cpu().numpy()
        mid,wh=xy[:,:2],xy[:,2:]
        boxes=np.clip(np.c_[mid-wh/2,mid+wh/2]*[w,h,w,h],0,[w,h,w,h])
        assert np.isfinite(boxes).all() and np.isfinite(scores).all()
        keep=[]
        for k in np.argsort(-scores,kind='stable'):
            if scores[k]<DET_THRESHOLD:break
            if min(boxes[k,2:]-boxes[k,:2])<5:continue
            if keep and (iou(boxes[k],boxes[keep])>NMS_IOU).any():continue
            keep.append(k)
        return [(boxes[k].tolist(),float(scores[k])) for k in keep]
    return locate
def geometry(masks,scores,box):
    x,y,X,Y=box
    x0,y0=int(x),int(y)
    x1,y1=math.ceil(X),math.ceil(Y)
    area=(X-x)*(Y-y)
    for k in np.argsort(-np.asarray(scores)):
        m=np.ascontiguousarray(masks[k],dtype=np.uint8)
        count,labels,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
        if count<2:continue
        hits=np.bincount(labels[y0:y1,x0:x1].ravel(),minlength=count)
        idx=int(hits[1:].argmax()+1)
        a,b,w,h,n=map(int,stats[idx])
        if n<cfg['min_fraction']*area or hits[idx]<cfg['min_inside']*n:continue
        overlap=float(iou(box,[[a,b,a+w,b+h]])[0])
        if overlap<cfg['min_iou']:continue
        part=(labels[b:b+h,a:a+w]==idx).astype(np.uint8)
        pts=cv2.findNonZero(part)
        (cx,cy),(rw,rh),angle=cv2.minAreaRect(pts)
        cx+=a
        cy+=b
        if min(rw,rh)<5:continue
        info=dict(mask=int(k+1),overlap=overlap,component_area=n)
        if max(rw,rh)/min(rw,rh)<cfg['min_aspect']:
            return dict(info,rect=box,angle=0.,fallback='hampir_persegi')
        while angle>=45:
            rw,rh=rh,rw
            angle-=90
        while angle< -45:
            rw,rh=rh,rw
            angle+=90
        rect=[cx-rw/2,cy-rh/2,cx+rw/2,cy+rh/2]
        return dict(info,rect=rect,angle=float(angle),fallback='')
    return dict(mask=None,rect=box,angle=0.,fallback='mask_tidak_layak')
import urllib.error
# Referensi SHA-256 https://huggingface.co/segments-arnaud/sam_vit_b/blob/main/sam_vit_b_01ec64.pth
SAM_SHA256='ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'
def verified_sam():
    filename='sam_vit_b_01ec64.pth'
    path=Path(SAM_PATH) if SAM_PATH else Path('/tmp')/filename
    if path.is_file():
        digest_sam=sha(path)
        print('SHA-256 SAM',digest_sam)
        if digest_sam==SAM_SHA256:
            print('Checkpoint SAM terverifikasi',path)
            return path
        print('Hash tidak cocok. Ukuran file',path.stat().st_size,'byte')
    if SAM_PATH:
        raise ValueError(f'Periksa SAM_PATH {path}. File harus SAM ViT-B asli. File Anda tidak diubah.')
    urls=['https://dl.fbaipublicfiles.com/segment_anything/'+filename,
          'https://huggingface.co/segments-arnaud/sam_vit_b/resolve/main/'+filename]
    errors=[]
    for url in urls:
        tmp=path.with_suffix('.download.part')
        try:
            print('Mengunduh',url)
            with urllib.request.urlopen(url,timeout=120) as res, tmp.open('wb') as f:
                shutil.copyfileobj(res,f,1024**2)
            observed=sha(tmp)
            if observed!=SAM_SHA256:
                raise ValueError(f'Ukuran {tmp.stat().st_size} byte, SHA-256 {observed}')
            tmp.replace(path)
            print('Checkpoint SAM terverifikasi',path)
            return path
        except (OSError,ValueError,urllib.error.URLError) as exc:
            errors.append(f'{url} — {exc}')
        finally:
            tmp.unlink(missing_ok=True)
    raise RuntimeError('Checkpoint SAM ViT-B belum diperoleh. Periksa koneksi atau file lokal. '+str(errors))

class SAMError(RuntimeError):
    pass

def sam_step(stage,fn,*args,**kwargs):
    if "ROI" not in stage:logging.getLogger("herbarium").warning("M4 | %s",stage)
    try:
        return fn(*args,**kwargs)
    except Exception as exc:
        raise SAMError(f"M4 gagal saat {stage} ({type(exc).__name__}). Lihat log server.") from exc

# Mode CPU Streamlit. Bobot dan operasi SAM tetap menggunakan float32.
import ctypes
import sys
from types import MethodType

def release_memory():
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass

def memory_log(stage):
    """RSS proses dan penggunaan seluruh cgroup (termasuk cache file)."""
    try:
        rss = next(line for line in Path('/proc/self/status').read_text().splitlines()
                   if line.startswith('VmRSS:'))
        msg = f'RSS {int(rss.split()[1])/1024:.0f} MiB'
    except (OSError, ValueError, StopIteration, IndexError):
        msg = 'RSS tak tersedia'
    root = Path('/sys/fs/cgroup')
    for field in ('memory.current','memory.max','memory.events'):
        try:
            val = (root/field).read_text().strip()
            if field == 'memory.events':
                val = ','.join(x for x in val.splitlines() if x.startswith('oom'))
            elif val.isdigit():
                val = f'{int(val)/1048576:.0f} MiB'
            msg += f' | {field} {val}'
        except OSError:
            pass
    print(f'RAM | {stage} | {msg}', flush=True)

def _global_attention(self, x):
    """SAM ViT-B. Satu head lengkap per iterasi, tanpa memangkas token.
    Mengikuti Attention.forward di segment_anything/modeling/image_encoder.py
    (Meta Platforms, Inc. and affiliates, Apache-2.0).
    """
    from segment_anything.modeling.image_encoder import add_decomposed_rel_pos
    B, H, W, _ = x.shape
    qkv = self.qkv(x).reshape(B,H*W,3,self.num_heads,-1).permute(2,0,3,1,4)
    q,k,v = qkv.reshape(3,B*self.num_heads,H*W,-1).unbind(0)
    parts = []
    for i in range(q.shape[0]):
        qi = q[i:i+1]
        attn = (qi * self.scale) @ k[i:i+1].transpose(-2,-1)
        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(
                attn, qi, self.rel_pos_h, self.rel_pos_w, (H,W), (H,W))
        attn = attn.softmax(dim=-1)
        parts.append(attn @ v[i:i+1])
        del attn
    out = torch.cat(parts,dim=0).view(B,self.num_heads,H,W,-1)
    return self.proj(out.permute(0,2,3,1,4).reshape(B,H,W,-1))

def _load_sam(factory, predictor, path):
    if device.type != 'cpu':
        return predictor(factory(checkpoint=str(path)).eval().to(device))
    # File asli terverifikasi. mmap menghindari salinan penuh saat membaca bobot.
    model = factory(checkpoint=None)
    state = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval()
    if os.getenv('LEAF_SAM_REFERENCE','0') != '1':
        count = 0
        for block in model.image_encoder.blocks:
            if block.window_size == 0:
                block.attn.forward = MethodType(_global_attention, block.attn)
                count += 1
        if count != 4:
            raise RuntimeError('Arsitektur SAM ViT-B tidak sesuai. Periksa versi segment-anything.')
        print('M4 | SAM ViT-B FP32 | 4 blok global | 1 head per iterasi',flush=True)
    release_memory()
    memory_log('SAM siap')
    return predictor(model)

def sam_model():
    try:
        from segment_anything import sam_model_registry,SamPredictor
    except ImportError as exc:
        raise SAMError("M4 gagal mengimpor segment_anything. Periksa requirements.txt dan log instalasi.") from exc
    path=sam_step('unduh dan verifikasi bobot SAM',verified_sam)
    return sam_step('memuat SAM ViT-B',_load_sam,sam_model_registry['vit_b'],SamPredictor,path)
import cv2,itertools
CACHE_SIZE,FRAME_CTX,IMG_SIZE,EVAL_MARGIN=320,1.5,SIDE,MARGIN
class_names=CLASSES
def box_corners(bbox, rot_deg=0.0, expand=0.0):
    # bbox=(x1,y1,x2,y2) format CVAT; rotasi searah jarum jam (derajat) terhadap pusat box
    x1, y1, x2, y2 = map(float, bbox)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * (1 + expand), (y2 - y1) * (1 + expand)
    th = np.deg2rad(rot_deg); c, s = np.cos(th), np.sin(th)
    local = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]], np.float32)
    R = np.array([[c, -s], [s, c]], np.float32)
    return (local @ R.T + np.array([cx, cy], np.float32)).astype(np.float32), w, h

def rotated_crop(img, bbox, rot_deg=0.0, expand=0.0):
    # Meluruskan area box (termasuk box berotasi dari CVAT). Area di luar foto diisi PUTIH.
    corners, w, h = box_corners(bbox, rot_deg, expand)
    W, H = max(int(round(w)), 2), max(int(round(h)), 2)
    dst = np.array([[0, 0], [W-1, 0], [W-1, H-1], [0, H-1]], np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

def make_frame(obj, box=None, cache=CACHE_SIZE, ctx=FRAME_CTX):
    # obj: HxWx3 uint8. box=(y1,x1,y2,x2) dalam piksel obj (default: seluruh obj).
    # Hasil: frame putih persegi (cache x cache) + box ternormalisasi (y1,x1,y2,x2) di dalam frame.
    H, W = obj.shape[:2]
    y1, x1, y2, x2 = (0, 0, H, W) if box is None else box
    bh, bw = max(y2 - y1, 1.0), max(x2 - x1, 1.0)
    side = ctx * max(bh, bw); s = cache / side
    cy0, cx0 = (y1 + y2) / 2, (x1 + x2) / 2
    ya, xa = cy0 - side / 2, cx0 - side / 2             # sudut kiri-atas region (piksel obj, float)
    ya_i, xa_i = int(math.floor(max(ya, 0))), int(math.floor(max(xa, 0)))
    yb_i, xb_i = int(math.ceil(min(ya + side, H))), int(math.ceil(min(xa + side, W)))
    canvas = np.full((cache, cache, 3), 255, np.uint8)
    if yb_i > ya_i and xb_i > xa_i:
        sub = obj[ya_i:yb_i, xa_i:xb_i]
        nh, nw = max(int(round((yb_i - ya_i) * s)), 1), max(int(round((xb_i - xa_i) * s)), 1)
        r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        oy, ox = int(round((ya_i - ya) * s)), int(round((xa_i - xa) * s))
        ys, xs = max(0, -oy), max(0, -ox); yd, xd = max(0, oy), max(0, ox)
        hh, ww = min(nh - ys, cache - yd), min(nw - xs, cache - xd)
        if hh > 0 and ww > 0:
            canvas[yd:yd+hh, xd:xd+ww] = r[ys:ys+hh, xs:xs+ww]
    nb = np.array([(y1 - ya) * s, (x1 - xa) * s, (y2 - ya) * s, (x2 - xa) * s], np.float32) / cache
    return canvas, nb

def square_view(img, box, margin=0.0, shift_y=0.0, shift_x=0.0, scale=1.0):
    import tensorflow as tf
    # Crop persegi di sekitar box (ternormalisasi), sisi = sisi terpanjang objek x (1+margin) x scale.
    img = tf.cast(img, tf.float32)
    y1, x1, y2, x2 = tf.unstack(tf.cast(box, tf.float32))
    obj = tf.maximum(y2 - y1, x2 - x1)
    cy = (y1 + y2) / 2. + shift_y * obj
    cx = (x1 + x2) / 2. + shift_x * obj
    half = obj * (1. + margin) * scale / 2.
    b = tf.stack([cy - half, cx - half, cy + half, cx + half])[None]
    v = tf.image.crop_and_resize(img[None], b, [0], [IMG_SIZE, IMG_SIZE],
                                 method='bilinear', extrapolation_value=255.)
    return v[0]

def frame224(img):
    import tensorflow as tf
    frame,box=make_frame(img)
    with tf.device('/CPU:0'):return square_view(frame,box,margin=EVAL_MARGIN).numpy()
def vote(labels,conf,rule):
    if not labels:return 'TANPA_ROI',0.,False
    counts=Counter(labels)
    top=max(counts.values())
    ties=[k for k,v in counts.items() if v==top]
    if rule=='class_order':winner=min(ties,key=class_names.index)
    elif rule=='confidence':winner=max(ties,key=lambda k:sum(v for name,v in zip(labels,conf) if name==k))
    else:winner=ties[0]
    return winner,top/len(labels),len(ties)>1

def cam_mobile(crop,cam_net):
    x=tf.convert_to_tensor(np.array(crop,np.float32)[None])
    with tf.GradientTape() as tape:
        tape.watch(x)
        fmap,z=cam_net(x,training=False)
        k=tf.argmax(z[0],output_type=tf.int32)
        target=tf.gather(z[0],k)
    grad=tape.gradient(target,fmap)
    if grad is None:raise RuntimeError('Gradien feature map tidak tersedia')
    weights=tf.reduce_mean(grad,axis=(1,2),keepdims=True)
    heat=tf.nn.relu(tf.reduce_sum(fmap*weights,axis=-1))[0].numpy()
    assert np.isfinite(heat).all()
    valid=bool(np.ptp(heat)>1e-12)
    heat=(heat-heat.min())/np.ptp(heat) if valid else np.zeros_like(heat)
    heat=cv2.resize(heat,(SIDE,SIDE))
    rgb=np.clip(crop,0,255).astype('uint8')
    colors=cv2.cvtColor(cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
    overlay_img=cv2.addWeighted(rgb,.55,colors,.45,0) if valid else rgb.copy()
    idx=int(k.numpy())
    return rgb,heat,overlay_img,CLASSES[idx],float(tf.nn.softmax(z)[0,idx]),valid

def cam_dino(crop,dino):
    last=next(b for b in dino.vit.modules() if isinstance(b,nn.ModuleList) and len(b)==dino.vit.config.num_hidden_layers)[-1]
    norm=next((getattr(last,k) for k in ('norm1','layernorm_before','input_layernorm') if hasattr(last,k)),None)
    if norm is None:raise ValueError('Periksa nama LayerNorm blok terakhir DINOv2')
    seen=[]
    hook=norm.register_forward_hook(lambda mod,args,out:seen.append(out))
    try:
        with torch.enable_grad():
            x=torch.tensor(np.asarray(crop),device=device,dtype=torch.float32).unsqueeze(0).requires_grad_(True)
            z=dino(x)
            idx=int(z.argmax(1).item())
            f=seen[-1]
            g=torch.autograd.grad(z[0,idx],f)[0]
            side=SIDE//int(dino.vit.config.patch_size)
            f,g=f[:,-side**2:],g[:,-side**2:]
            h=(f*g.mean(1,keepdim=True)).sum(-1).relu().reshape(side,side).detach().cpu().numpy()
            assert np.isfinite(h).all()
            valid=bool(np.ptp(h)>1e-12)
            h=(h-h.min())/np.ptp(h) if valid else np.zeros_like(h)
            h=cv2.resize(h,(SIDE,SIDE))
            rgb=np.clip(crop,0,255).astype(np.uint8)
            colors=cv2.applyColorMap(np.uint8(h*255),cv2.COLORMAP_JET)[:,:,::-1].copy()
            overlay_img=cv2.addWeighted(rgb,.55,colors,.45,0) if valid else rgb.copy()
            return rgb,h,overlay_img,CLASSES[idx],float(z.softmax(1)[0,idx].item()),valid
    finally:hook.remove()

class Engine:
    def __init__(self,source):
        self.root=unpack(source)
        self.lock=threading.RLock()
        self.net=self.locate=self.sam=self.cam=None
        self.key=None
        self.lean=device.type=='cpu'  # Selalu hemat RAM untuk deployment CPU
    def classifier(self,key):
        global tf
        if self.key==key:return
        self.net=self.cam=self.key=None
        gc.collect()
        folder=self.root/key/'model_terpilih'
        if key=='MobileNetV2':
            import tensorflow as tf
            self.net=tf.keras.models.load_model(folder/'MobileNetV2_best.keras',compile=False,safe_mode=True)
            self.cam=tf.keras.Model(self.net.input,[self.net.get_layer('cam_features').output,self.net.output])
        elif key=='DINOv2':
            from transformers import AutoModel,AutoImageProcessor
            vit,info=AutoModel.from_pretrained(folder,local_files_only=True,output_loading_info=True)
            if any(info.get(k) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')):raise ValueError('Bobot DINOv2 tidak sesuai. Samakan versi transformers dengan training.')
            proc=AutoImageProcessor.from_pretrained(folder,local_files_only=True)
            self.net=DINOv2Leaf(vit,proc)
            self.net.head.load_state_dict(torch.load(folder/'head.pt',map_location='cpu',weights_only=True))
            self.net.to(device).eval()
        else:raise ValueError('Classifier tidak dikenali.')
        self.key=key
    def probability(self,x):
        if self.key=='MobileNetV2':return tf.nn.softmax(self.net(x,training=False),axis=-1).numpy()
        with torch.inference_mode():
            return self.net(torch.from_numpy(x).to(device)).softmax(-1).cpu().numpy()
    def explain(self,key,crop):
        with self.lock:
            self.classifier(key)
            return cam_mobile(crop,self.cam) if key=='MobileNetV2' else cam_dino(crop,self.net)
    def run(self,im,key,method):
        rows,crops,vote_result,secs,_=self.analyze(im,key,method,{})
        return rows,crops,vote_result,secs

    def analyze(self,im,key,method,memo):
        # memo dimiliki satu sesi dan satu foto, tidak disimpan dalam model global.
        start=time.perf_counter()
        marks={}
        last=start
        def mark(label):
            nonlocal last
            t=time.perf_counter()
            marks[label]=round(t-last,3)
            last=t
        with self.lock:
            mark('Antrean')
            if 'boxes' not in memo:
                if self.lean and self.net is not None:
                    self.net=self.key=self.cam=None
                    release_memory()
                if self.locate is None:self.locate=detector()
                mark('Siapkan Grounding DINO')
                try:memo['boxes']=self.locate(im)
                finally:
                    if self.lean:
                        self.locate=None
                        release_memory()
                mark('Deteksi dan pelepasan memori')
            else:mark('Deteksi dari sesi')
            boxes=memo['boxes']
            if not boxes:return [],[],None,time.perf_counter()-start,marks
            if len(boxes)>120:raise ValueError('Lebih dari 120 kandidat. Gunakan foto lebih dekat.')
            arr=np.asarray(im)
            if method not in memo:
                rois=[]
                try:
                    if method=='M4':
                        if self.lean and self.net is not None:
                            self.net=self.key=self.cam=None
                            gc.collect()
                        if self.lean:
                            release_memory()
                        memory_log('sebelum SAM')
                        if self.sam is None:self.sam=sam_model()
                        mark('Siapkan SAM')
                        with torch.inference_mode():
                            sam_step('enkoding gambar SAM',self.sam.set_image,np.ascontiguousarray(arr))
                        # SamPredictor.predict hanya memakai embedding, prompt encoder dan decoder.
                        # Dalam mode hemat, predictor selalu dibuang setelah satu foto.
                        if self.lean and hasattr(self.sam,'model'):
                            self.sam.model.image_encoder.blocks = nn.ModuleList()  # img_size dipakai postprocess_masks
                            release_memory()
                        memory_log('selesai enkoding SAM')
                        mark('Enkoding gambar SAM')
                    for i,(box,score) in enumerate(boxes,1):
                        g=dict(rect=box,angle=0.,fallback='')
                        if method=='M4':
                            masks,scores,_=sam_step(f'segmentasi ROI {i}',self.sam.predict,box=np.array(box,dtype=np.float32),multimask_output=True)
                            g=sam_step(f'geometri ROI {i}',geometry,masks,scores,box)
                            del masks
                        rois.append(dict(id=i,box=box,score=score,**g))
                finally:
                    if self.sam is not None:self.sam.reset_image()
                    if self.lean and self.sam is not None:
                        self.sam=None
                        release_memory()
                        memory_log('SAM dilepas')
                memo[method]=rois
                mark('Geometri '+method)
            else:mark('Geometri dari sesi')
            rois=[dict(b) for b in memo[method]]
            self.classifier(key)
            mark('Siapkan classifier')
            crops=[frame224(rotated_crop(arr,r['rect'],r['angle'])) for r in rois]
            mark('Crop dan resize')
            for i in range(0,len(crops),8):
                probs=self.probability(np.stack(crops[i:i+8]).astype(np.float32,copy=False))
                if not np.isfinite(probs).all():raise ValueError('Output model tidak valid.')
                for r,q in zip(rois[i:i+8],probs):
                    r.update(label=CLASSES[int(q.argmax())],confidence=float(q.max()),probs=q.tolist())
            outcome=vote([r['label'] for r in rois],[r['confidence'] for r in rois],'first')
            mark('Klasifikasi dan voting')
            return rois,crops,outcome,time.perf_counter()-start,marks
