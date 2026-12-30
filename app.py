from pathlib import Path
import time,os,io,hashlib,csv,logging
import streamlit as st
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np
from bundle import MODELS,LABELS
st.set_page_config(page_title='Identifikasi daun',page_icon='🌿',layout='wide')
st.markdown("""<style>
.block-container{max-width:1140px;padding-top:2.7rem}
.hero{background:#103f34;color:#f7f7eb;border-radius:20px;padding:30px 34px;margin:0 0 1.3rem}
.hero small{letter-spacing:.16em;color:#b9e3cb;font-weight:600}
.hero h1{font-family:Georgia,serif;font-size:clamp(28px,4vw,45px);font-weight:500;color:#fff;padding:.6rem 0}
.hero p{color:#daeee4;margin:0}
[data-testid=stMetric]{border:1px solid #d7e5dc;padding:12px;border-radius:12px}
</style><div class="hero"><small>HERBARIUM &nbsp; / &nbsp; 10 SPESIES INDONESIA</small>
<h1>Kenali daun herbal</h1><p>Unggah foto untuk melihat kandidat daun, prediksi spesies, dan area yang memengaruhi keputusan model.</p></div>""",unsafe_allow_html=True)
@st.cache_resource(show_spinner=False)
def get_engine_v3():
    from engine import Engine
    return Engine(os.getenv('LEAF_SOURCE',str(Path(__file__).parent/'weights')))
def draw(im,rows):
    from engine import box_corners
    out=im.copy()
    dr=ImageDraw.Draw(out)
    fs=max(11,round(min(im.size)/40))
    try:font=ImageFont.truetype('DejaVuSans.ttf',fs)
    except OSError:font=ImageFont.load_default()
    for r in rows:
        pts=[tuple(map(round,p)) for p in box_corners(r['rect'],r['angle'])[0]]
        col='#ffb648' if r['fallback'] else '#52f8bd'
        dr.line(pts+pts[:1],fill=col,width=max(2,fs//7))
        label=f"{r['id']} {r['label']} {r['confidence']:.0%}"
        w=dr.textbbox((0,0),label,font=font)[2]
        x=max(0,min(pts[0][0],im.width-w-7))
        y=max(0,min(pts[0][1],im.height-fs-8))
        dr.rectangle((x,y,x+w+6,y+fs+6),fill='#102d25')
        dr.text((x+3,y+1),label,font=font,fill=col)
    return out
def failure(exc):
    logging.exception('Gagal memproses permintaan')
    if type(exc).__name__=='SAMError':
        st.error(str(exc))
        return
    st.error('Pemrosesan gagal. '+(str(exc) if isinstance(exc,ValueError) and len(str(exc))<95 else 'Periksa kapasitas memori, bobot dan koneksi di log server.'))
with st.sidebar:
    st.header('Pengaturan analisis')
    model_choice=st.selectbox('Model klasifikasi', [*MODELS,'Kedua model'])
    models=tuple(MODELS) if model_choice=='Kedua model' else (model_choice,)
    if len(models)>1:st.caption('MobileNetV2 dan DINOv2 dijalankan bergantian pada kandidat yang sama.')
    choice=st.radio('Ekstraksi ROI', ['M3 saja','M4 saja','Keduanya'])
    methods={'M3 saja':('M3',),'M4 saja':('M4',),'Keduanya':('M3','M4')}[choice]
    st.caption('M3 memakai kotak horizontal. M4 memakai SAM untuk menentukan orientasi dari kotak deteksi yang sama.')
    if len(methods)==2:
        st.caption('Kedua metode dijalankan bergantian untuk menghemat RAM. Setiap metode memiliki hasil voting sendiri.')
    quick=st.toggle('Pratinjau cepat · 1024 px',value=False)
    if quick:st.caption('Foto besar diperkecil sebelum deteksi. Hasil dapat berubah. Matikan untuk pengujian skripsi.')
    show=st.toggle('Tampilkan Grad-CAM',value=False)
    st.divider()
    st.caption('Spesies yang dikenali')
    st.write(' · '.join(LABELS))
    st.caption('Demo penelitian. Prediksi tidak memastikan identitas atau keamanan tanaman untuk dikonsumsi.')
up=st.file_uploader('Foto daun',type=['jpg','jpeg','png'],help='Gunakan foto tanpa informasi pribadi. Foto diproses di server.')
st.caption('JPG atau PNG · maksimal 10 MB dan 16 megapiksel. Aplikasi tidak menulis foto pengguna ke disk.')
if not up:
    st.session_state.pop('last',None)
    st.session_state.pop('memo',None)
    st.session_state.pop('last_cam',None)
    st.info('Pilih foto dengan daun yang terlihat jelas. Untuk hasil voting, gunakan satu spesies target per foto.')
    st.stop()
try:
    if up.size>10*1024**2:raise ValueError()
    content=up.getvalue()
    with Image.open(io.BytesIO(content)) as source:
        if source.format not in ('PNG','JPEG') or source.width*source.height>16000000 or min(source.size)<32 or max(source.size)>6500:raise ValueError()
        im=ImageOps.exif_transpose(source).convert('RGB')
        im.info.clear()
except Exception:
    st.error('Berkas tidak valid atau terlalu besar. Pilih JPG/PNG hingga 16 MP dengan sisi 32–6500 piksel.')
    st.stop()
if quick:im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
image_id=(hashlib.sha256(content).hexdigest(),quick)
if st.session_state.get('memo',{}).get('id')!=image_id:
    st.session_state.memo={'id':image_id,'outputs':{}}
    st.session_state.pop('last_cam',None)
memo=st.session_state.memo
from engine import release_memory, memory_log
from collections import OrderedDict
import cv2

pairs=[(k,m) for k in models for m in methods]
outputs=memo['outputs']
def token(pair):
    return (image_id,*pair)

# Satu Engine bersama. Semua perubahan model berada di dalam RLock Engine.
def switch_if_needed(eng,k):
    if eng.key is not None and eng.key!=k:
        eng.net=eng.cam=eng.key=None
        release_memory()
        memory_log('pergantian classifier')

# M4 dahulu agar enkoding SAM selesai sebelum classifier pertama dimuat.
jobs=[(k,m) for k in models for m in reversed(methods) if token((k,m)) not in outputs]
if jobs and st.button(f'Analisis foto · {len(jobs)} kombinasi',type='primary',width='stretch'):
    failed_sam=False
    for pos,(k,m) in enumerate(jobs,1):
        if failed_sam and m=='M4':continue
        try:
            with st.spinner(f'{pos}/{len(jobs)} · {k} · {m}…'):
                start=time.perf_counter()
                eng=get_engine_v3()
                with eng.lock:
                    switch_if_needed(eng,k)
                    setup=time.perf_counter()-start
                    rows,crops,outcome,elapsed,marks=eng.analyze(im,k,m,memo)
                    del crops
                    outputs[token((k,m))]=(rows,outcome,elapsed+setup,
                        {'Persiapan dan antrean':round(setup,3),**marks})
                    release_memory()
                    memory_log(k+' '+m+' selesai')
        except Exception as exc:
            st.error(f'{k} · {m} belum menghasilkan prediksi.')
            failure(exc)
            if 'boxes' not in memo:break
            if m=='M4' and 'M4' not in memo:failed_sam=True

results={p:outputs[token(p)] for p in pairs if token(p) in outputs}
if not results:
    st.image(im,caption='Foto masukan',width='stretch')
    st.stop()
if len(results)<len(pairs):
    st.warning('Belum tersedia · '+', '.join(' '.join(p) for p in pairs if p not in results)+'. Klik Analisis foto untuk melengkapinya.')
if not any(v[0] for v in results.values()):
    st.warning('Tidak ada kandidat daun yang ditemukan. Coba foto lebih dekat dengan cahaya merata.')
    st.image(im)
    st.stop()
by_id={p:{r['id']:r for r in v[0]} for p,v in results.items()}
ref=next(iter(by_id.values()))
ids=list(ref)
for (k,m),group in by_id.items():
    if list(group)!=ids or any(not np.array_equal(group[i]['box'],ref[i]['box']) for i in ids):
        st.error('Kotak deteksi berbeda. Unggah ulang foto untuk mengulang deteksi.')
        st.stop()
    other=next(g for (_,method),g in by_id.items() if method==m)
    if any(not np.array_equal(group[i]['rect'],other[i]['rect']) or
           group[i]['angle']!=other[i]['angle'] for i in ids):
        st.error('Geometri ROI berbeda antar model. Unggah ulang foto.')
        st.stop()

st.subheader(f'{len(ids)} kandidat · {len(results)} hasil')
st.caption('Voting dihitung terpisah per kombinasi. ID yang sama menunjukkan kotak deteksi yang sama.')
summary=[]
data=[]
for (k,m),(rows,outcome,elapsed,marks) in results.items():
    winner,frac,tie=outcome
    summary.append({'Model':k,'ROI':m,'Prediksi foto':winner,
                    'Suara':f"{sum(r['label']==winner for r in rows)}/{len(rows)} ({frac:.1%})",
                    'Seri':'Ya' if tie else 'Tidak'})
    for r in rows:
        data.append(dict(Model=k,Metode=m,ID=r['id'],Spesies=r['label'],Softmax=round(r['confidence'],5),
            Deteksi=round(r['score'],5),Sudut=round(r['angle'],2),Fallback=r['fallback'],
            KotakXYXY=str([round(v,2) for v in r['box']]),ROI_XYXY=str([round(v,2) for v in r['rect']])))
st.dataframe(summary,hide_index=True,width='stretch')
if any(v[1][2] for v in results.values()):st.caption('Jika suara seri, kelas seri yang muncul pertama dipilih.')
for m in methods:
    groups=[by_id[k,m] for k in models if (k,m) in by_id]
    if len(groups)==2:
        diff=sum(groups[0][i]['label']!=groups[1][i]['label'] for i in ids)
        st.write(f'**{m}** · Kedua model berbeda prediksi pada {diff} dari {len(ids)} kandidat.')
if len(models)>1:st.caption('Kesepakatan dan skor softmax tidak menentukan model yang lebih akurat. Untuk mengukur akurasi diperlukan label acuan.')

# Perkecil hanya gambar hasil untuk tampilan. ROI dan inferensi memakai citra semula.
preview=im.copy()
preview.thumbnail((1200,1200),Image.Resampling.LANCZOS)
sx,sy=preview.width/im.width,preview.height/im.height
for k in models:
    active=[m for m in methods if (k,m) in results]
    if not active:continue
    st.markdown('### '+k)
    if len(active)==2:
        changed=sum(by_id[k,'M3'][i]['label']!=by_id[k,'M4'][i]['label'] for i in ids)
        st.caption(f'Perubahan M3 ke M4 menghasilkan prediksi berbeda pada {changed} dari {len(ids)} kandidat.')
    for col,m in zip(st.columns(len(active)),active):
        rows,(winner,frac,tie),seconds,marks=results[k,m]
        with col:
            st.markdown(f'**{m} · {winner} · {frac:.1%} suara**')
            scaled=[dict(r,rect=np.asarray(r['rect'])*[sx,sy,sx,sy]) for r in rows]
            st.image(draw(preview,scaled),width='stretch')
            if m=='M4':
                n=sum(bool(r['fallback']) for r in rows)
                st.caption(f'Oranye · {n} kandidat kembali memakai kotak M3.')
            with st.expander(f'{k} · {m} · {seconds:.2f} detik'):
                st.table([{'Tahap':name,'Detik':v} for name,v in marks.items()])
del preview
st.caption('Waktu meliputi antrean dan pemuatan. Deteksi serta geometri bisa dipakai ulang sehingga durasi antar kombinasi tidak bisa dibandingkan langsung. Grad-CAM dihitung terpisah.')

from engine import frame224,rotated_crop
cam_cache=memo.setdefault('gallery_cam',OrderedDict())
def get_crop(p,i,arr):
    r=by_id[p][i]
    return frame224(rotated_crop(arr,r['rect'],r['angle']))

def prepare_cams(arr,selected):
    wanted=[(*p,i) for p in results for i in selected]
    for ck in list(cam_cache):
        if ck not in wanted:del cam_cache[ck]
    eng=get_engine_v3()
    # Selesaikan satu model untuk seluruh halaman sebelum pindah classifier.
    order=sorted(models,key=lambda k:k!=eng.key)
    for k in order:
        pending=[ck for ck in wanted if ck[0]==k and ck not in cam_cache]
        if not pending:continue
        try:
            with st.spinner(f'Grad-CAM · {k} · {len(pending)} potongan…'):
                with eng.lock:
                    switch_if_needed(eng,k)
                    for ck in pending:
                        _,m,i=ck
                        crop=get_crop((k,m),i,arr)
                        start=time.perf_counter()
                        rgb,h,ov,label,prob,valid=eng.explain(k,crop)
                        color=cv2.applyColorMap(np.uint8(h.clip(0,1)*255),cv2.COLORMAP_JET)[:,:,::-1].copy()
                        cam_cache[ck]=(rgb,color,ov,label,valid,time.perf_counter()-start)
                    release_memory()
        except Exception as exc:failure(exc)

def render_candidate(p,i,arr,detail_mode):
    k,m=p
    r=by_id[p][i]
    st.markdown(f"**{k} · {m} · {r['label']} · {r['confidence']:.1%}**")
    if r['fallback']:st.caption('Kotak M3 digunakan · '+r['fallback'].replace('_',' '))
    elif m=='M4':st.caption(f"Sudut ROI {r['angle']:.1f}°")
    ck=(k,m,i)
    if not show or ck not in cam_cache:
        if show:st.caption('Grad-CAM belum tersedia.')
        st.image(get_crop(p,i,arr).clip(0,255).astype('uint8'),caption='ROI asli',width='stretch')
    else:
        rgb,color,ov,label,valid,duration=cam_cache[ck]
        if not valid:
            st.image(rgb,caption='ROI asli',width='stretch')
            st.caption('Grad-CAM tidak memiliki variasi pada ROI ini.')
        else:
            for c,img,title in zip(st.columns(3),(rgb,color,ov),('ROI asli','Grad-CAM','Overlay')):
                c.image(img,caption=title,width='stretch')
            if label!=r['label']:st.warning(f'Grad-CAM untuk {label} berbeda dari prediksi batch.')
        st.caption(f'Grad-CAM awal {duration:.2f} s')
    if detail_mode:
        with st.expander('Skor seluruh kelas · '+k+' '+m):
            for name,q in sorted(zip(LABELS,r['probs']),key=lambda z:-z[1]):
                st.progress(float(np.clip(q,0,1)),text=f'{name} · {q:.2%}')

tab,detail=st.tabs(['Periksa kandidat','Tabel prediksi'])
with tab:
    view=st.radio('Tampilan ROI',['Galeri semua ROI','Satu kandidat'],horizontal=True)
    st.caption('Potongan masukan berukuran 224 × 224 piksel. Satu kotak bisa memuat beberapa daun. Skor ditampilkan untuk 10 kelas.')
    if show:st.caption('Warna hangat menunjukkan kontribusi positif yang lebih kuat. Skala warna dinormalisasi per potongan.')
    single=view=='Satu kandidat'
    if single:
        selected=[st.selectbox('Pilih ID daun',ids)]
    else:
        size=min(4,8//len(results)) if show else min(12,24//len(results))
        pages=(len(ids)+size-1)//size
        page_labels=[f'{p+1} dari {pages} · ID {ids[p*size]}–{ids[min(len(ids),(p+1)*size)-1]}' for p in range(pages)]
        page=page_labels.index(st.selectbox('Halaman',page_labels)) if pages>1 else 0
        selected=ids[page*size:(page+1)*size]
    arr=np.asarray(im)
    if show:prepare_cams(arr,selected)
    else:cam_cache.clear()
    for i in selected:
        with st.container(border=True):
            st.markdown(f'**ID {i}**')
            for m in methods:
                active=[(k,m) for k in models if (k,m) in results]
                if not active:continue
                if len(models)==1:active=list(results)
                for col,p in zip(st.columns(len(active)),active):
                    with col:
                        try:render_candidate(p,i,arr,single)
                        except Exception as exc:failure(exc)
                if len(models)==1:break
    del arr
with detail:
    side=[{'ID':i,**{f'{k} · {m}':f"{g[i]['label']} ({g[i]['confidence']:.1%})" for (k,m),g in by_id.items()}} for i in ids]
    st.dataframe(side,hide_index=True,width='stretch')
    st.dataframe(data,hide_index=True,width='stretch')
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(data[0]))
writer.writeheader()
writer.writerows(data)
st.download_button('Unduh tabel CSV',buf.getvalue(),f"{'_'.join(models)}_{'_'.join(methods)}.csv",'text/csv')
# Satu unduhan resolusi penuh sesuai permintaan, bukan empat buffer PNG.
options={k+' · '+m:(k,m) for k,m in results}
chosen=options[st.selectbox('Foto hasil yang akan diunduh',list(options))]
if st.button('Siapkan foto hasil'):
    png=io.BytesIO()
    draw(im,results[chosen][0]).save(png,format='PNG')
    st.download_button('Unduh foto hasil',png.getvalue(),'_'.join(chosen)+'.png','image/png')
    del png
