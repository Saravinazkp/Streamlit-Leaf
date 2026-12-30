# Herbarium — demo klasifikasi daun
Sumber untuk Streamlit Community Cloud dan Kaggle. Tidak perlu IHLD, anotasi, training, atau roi_tables. Gunakan hanya ZIP model_only tepercaya dari notebook gabungan. File model tidak disertakan pada paket sumber. Jangan unggah ZIP lewat antarmuka publik.

## Publikasi di Streamlit Community Cloud
1. Cara termudah adalah menjalankan notebook Kaggle sampai menghasilkan Herbarium_Community_Ready.zip. Ekstrak ZIP tersebut pada komputer. Jika hanya memiliki paket sumber ini dan belum ada weights/parts.json, ekstrak paket sumber kemudian jalankan dari direktori aplikasi dengan Python 3.11 `python bundle.py "/lokasi/paired_ihld_01_XXXX_model_only.zip"`. Ini membuat folder weights berisi pecahan biner 18 MiB beserta indeks dan memeriksa hash. Jangan ekstrak pecahan tersebut.
2. Buat repository GitHub PRIVAT baru milik Anda. Unggah isi direktori sehingga app.py, bundle.py, engine.py, verify.py, requirements.txt, .streamlit/config.toml dan weights/parts.json serta semua weights/part_*.bin ada pada cabang main. Gunakan Git atau GitHub Desktop jika unggahan browser sulit. Jangan unggah data penelitian, token, secrets, ZIP asli atau catatan pribadi. Pecahan biner bukan enkripsi. Repository publik membuat model bisa diunduh publik.
3. Buka https://share.streamlit.io/ dan hubungkan akun GitHub dengan akses repo privat. Pilih Create app, deploy dari GitHub. Tentukan repository, branch main dan entrypoint app.py. Advanced settings → Python 3.11. Deploy. Pastikan model dan hasil prediksi valid dahulu.
4. App settings → Sharing → aktifkan akses publik (Anyone / Make public). Uji URL *.streamlit.app di jendela incognito tanpa login dan coba JPG. Jika menu publik tidak tersedia, periksa izin admin dan kebijakan workspace. Mengunggah kode ke GitHub saja belum membuat aplikasi online.
5. Kaggle hanya diperlukan untuk pembuatan paket jika menggunakan cara pertama. Community Cloud menjalankan aplikasi di mesin terpisah. Jika mengganti bobot, ganti semua bagian dan parts.json sekaligus lalu reboot app. Untuk menghentikan akses publik, ubah Sharing ke privat atau hapus app.

## Pemakaian
- M3 memakai Grounding DINO Tiny dengan prompt a single leaf., skor 0,23 dan NMS 0,60. M4 memakai kandidat yang sama dan geometri SAM ViT-B, serta fallback M3. Kotak yang tidak lolos geometri tetap mendapat suara. Model klasifikasi dilatih sebelumnya pada IHLD. Satu suara per kandidat, seri dimenangkan kelas seri pertama. Tidak ada deteksi berarti tidak ada voting.
- SAM diunduh hanya untuk M4. File sam_vit_b_01ec64.pth lokal dapat disetel dengan variabel lingkungan SAM_PATH. Grad-CAM untuk satu ROI pilihan menggunakan logit kelas prediksi. Warna antar ROI tidak langsung sebanding. Aplikasi tidak menulis unggahan pengguna ke disk. Foto diproses di server, jangan gunakan data sensitif.
- Tidak ada SLA. Grounding DINO, TensorFlow, PyTorch dan SAM dapat melampaui sumber daya host CPU gratis. Mulai dengan M3, satu foto dan Grad-CAM mati. Pada CPU model besar dilepas setelah tahap terkait, sehingga inferensi ulang bisa lambat. Jika terjadi OOM tetap gunakan sumber yang sama pada server dengan memori lebih besar atau demo Kaggle sementara. Pada GPU, gunakan pustaka GPU bawaan Kaggle, jangan instal requirements CPU di notebook.
- Jika bobot DINOv2 gagal dimuat lintas versi transformers, cocokkan versi dengan Kaggle training. Jangan gunakan model yang memunculkan peringatan parameter acak. Kegagalan checkpoint perlu diperbaiki pada paket, tidak memerlukan training ulang bila tersedia bobot asli.
- Lokal Linux x86_64 dengan Python 3.11: instal Git, buat virtual environment, jalankan `python -m pip install -r requirements.txt`, lalu `python verify.py` dan `python -m streamlit run app.py`. Untuk mencoba juga M3/M4 gunakan `python verify.py foto_daun.jpg`.

Dokumentasi resmi
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app
- https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
