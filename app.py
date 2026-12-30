from pathlib import Path
import os,io,hashlib,csv,logging
import streamlit as st
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np
from bundle import MODELS,LABELS
st.set_page_config(page_title='Herbarium • Identifikasi daun',page_icon='🌿',layout='wide')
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
def get_engine():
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
    st.error('Pemrosesan gagal. '+(str(exc) if isinstance(exc,ValueError) and len(str(exc))<95 else 'Periksa kapasitas memori, bobot dan koneksi di log server.'))
with st.sidebar:
    st.header('Pengaturan analisis')
    key=st.selectbox('Model klasifikasi',MODELS)
    roi=st.radio('Ekstraksi ROI',['M3','M4'],format_func=lambda x:('M3 · Kotak horizontal' if x=='M3' else 'M4 · Kotak berorientasi'))
    st.caption('Grounding DINO menemukan kandidat daun. M4 memakai SAM untuk menentukan orientasi sehingga proses dapat lebih lama.')
    show=st.toggle('Tampilkan Grad-CAM',value=True)
    st.divider()
    st.caption('Spesies yang dikenali')
    st.write(' · '.join(LABELS))
    st.caption('Demo penelitian. Prediksi tidak memastikan identitas atau keamanan tanaman untuk dikonsumsi.')
up=st.file_uploader('Foto daun',type=['jpg','jpeg','png'],help='Gunakan foto tanpa informasi pribadi. Foto diproses di server.')
st.caption('JPG atau PNG · maksimal 10 MB dan 16 megapiksel. Aplikasi tidak menulis foto pengguna ke disk.')
if not up:
    st.session_state.pop('last',None)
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
token=(hashlib.sha256(content).hexdigest(),key,roi)
if st.session_state.get('last',(None,))[0]!=token:st.session_state.pop('last',None)
go=st.button('Analisis foto',type='primary',use_container_width=True)
if go:
    st.session_state.pop('last',None)
    try:
        with st.spinner('Mendeteksi dan mengklasifikasikan daun. Pemuatan bobot pertama dapat memakan beberapa menit…'):
            st.session_state.last=(token,get_engine().run(im,key,roi))
    except Exception as exc:failure(exc)
if 'last' not in st.session_state:
    st.image(im,caption='Foto masukan',use_container_width=True)
    st.stop()
rows,crops,outcome,elapsed=st.session_state.last[1]
if not rows:
    st.warning('Tidak ada kandidat daun yang ditemukan. Coba foto lebih dekat dengan cahaya merata.')
    st.image(im)
    st.stop()
winner,fraction,tie=outcome
a,b,c,d=st.columns([1.6,1,1,1])
a.metric('Suara terbanyak',winner)
b.metric('Proporsi suara',f'{fraction:.1%}')
c.metric('Kandidat',len(rows))
d.metric('Proses awal',f'{elapsed:.2f} s')
st.caption(f'{key} · {roi} · Waktu mencakup pemuatan awal jika diperlukan, tanpa Grad-CAM. Jika spesies bercampur, baca hasil per kotak.')
if tie:st.warning('Suara seri. Kelas seri yang pertama muncul dipilih sesuai aturan eksperimen.')
out=draw(im,rows)
st.image(out,caption='Hijau = ROI terpilih. Oranye = M4 kembali memakai kotak M3.',use_container_width=True)
data=[dict(ID=r['id'],Spesies=r['label'],Softmax=round(r['confidence'],5),Deteksi=round(r['score'],5),
           Sudut=round(r['angle'],2),Fallback=r['fallback'],KotakXYXY=str([round(v,2) for v in r['box']]),
           ROI_XYXY=str([round(v,2) for v in r['rect']])) for r in rows]
tab,detail=st.tabs(['Periksa kandidat','Tabel prediksi'])
with tab:
    idx=st.selectbox('Pilih ID daun',range(len(rows)),format_func=lambda i:f"{i+1} · {rows[i]['label']} · {rows[i]['confidence']:.1%}")
    st.caption('Skor softmax adalah skor model di antara 10 kelas. Benda lain tetap dapat memperoleh skor tinggi.')
    if show:
        try:
            with st.spinner('Menghitung Grad-CAM kandidat terpilih…'):
                rgb,h,ov,label,prob,valid=get_engine().explain(key,crops[idx])
            if not valid:st.warning('Tidak ada variasi pada peta Grad-CAM.')
            for col,img,text in zip(st.columns(3),[rgb,h.clip(0,1),ov],['ROI asli','Grad-CAM','Overlay']):
                if text=='Grad-CAM':
                    import cv2
                    img=cv2.applyColorMap(np.uint8(img*255),cv2.COLORMAP_JET)[:,:,::-1].copy()
                col.image(img,caption=text,use_container_width=True)
            st.caption('Warna hangat menunjukkan kontribusi positif yang lebih kuat terhadap kelas prediksi pada ROI ini.')
        except Exception as exc:failure(exc)
    else:st.image(crops[idx].clip(0,255).astype('uint8'),caption='ROI asli')
    with st.expander('Skor seluruh kelas'):
        for name,q in sorted(zip(LABELS,rows[idx]['probs']),key=lambda z:-z[1]):
            st.progress(float(np.clip(q,0,1)),text=f'{name} · {q:.2%}')
with detail:st.dataframe(data,hide_index=True,use_container_width=True)
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(data[0]))
writer.writeheader()
writer.writerows(data)
png=io.BytesIO()
out.save(png,format='PNG')
a,b=st.columns(2)
a.download_button('Unduh tabel CSV',buf.getvalue(),f'{key}_{roi}.csv','text/csv')
b.download_button('Unduh foto hasil',png.getvalue(),f'{key}_{roi}.png','image/png')
