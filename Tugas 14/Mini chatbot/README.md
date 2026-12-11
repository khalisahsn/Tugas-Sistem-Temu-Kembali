# Nusa Akademika

**Asisten Informasi Akademik Universitas Negeri Makassar**

Nusa Akademika adalah aplikasi tanya jawab berbasis Retrieval-Augmented
Generation (RAG) untuk dokumen resmi Universitas Negeri Makassar (UNM).
Jawaban diambil dari isi dokumen, disertai nama dokumen dan nomor halaman.
Antarmuka Streamlit dirancang modern, minimalis, dan responsif untuk desktop
maupun smartphone.

## Fitur

- **Welcome screen informatif** dengan sepuluh pertanyaan akademik pilihan
  dalam tiga kategori:
  - Profil dan Tata Kelola Universitas
  - Layanan dan Program Akademik
  - Administrasi dan Prosedur Akademik

  Setiap pertanyaan tampil sebagai kartu interaktif bernomor, dua kolom di
  desktop dan satu kolom di smartphone. Kartu terhubung langsung ke pipeline
  RAG yang sebenarnya, bukan jawaban hardcoded.
- **Tiga halaman utama**:
  - **Percakapan** — chat hybrid + reranker dengan jawaban streaming.
  - **Uji Generasi** — melihat potongan dokumen, konteks, prompt, dan jawaban
    LLM.
  - **Evaluasi Manual** — menjalankan pertanyaan uji dan mengisi skor 1–5.
- **Tampilan percakapan yang nyaman**: pesan pengguna di kanan dengan bubble
  biru muda, jawaban asisten di kiri dengan latar putih, indikator proses, dan
  dukungan format Markdown (heading, daftar, tabel, kode, dan tautan).
- **Saran pertanyaan lanjutan kontekstual** — tiga chip pendek di atas kolom
  input yang dihasilkan dari topik pertanyaan terbaru dan riwayat percakapan.
  Chip memakai alur pengiriman pesan yang sama, tidak mengulang pertanyaan yang
  sudah ditanyakan, dan tidak memanggil LLM tambahan.
- **Kolom input tetap di dasar layar** setelah pertanyaan atau saran diklik,
  sehingga percakapan panjang dan navigasi riwayat tidak memindahkan kolom
  ketik dari jangkauan.
- **Referensi dan Sumber Informasi** — expander berisi kartu dokumen
  terkelompok per dokumen dan halaman, lengkap dengan kategori, cuplikan isi
  yang dapat diperluas, serta tautan **Buka Dokumen** hanya jika URL asli
  tersedia. Tidak ada skor retrieval yang ditampilkan.
- **Sidebar minimalis dan dapat dilipat** dengan tombol **Percakapan Baru**
  berwarna primary blue, menu **Uji Generasi**, **Evaluasi Manual**, dan
  **Pengaturan**, riwayat percakapan yang dapat diklik, serta identitas
  aplikasi di bagian bawah. Status sistem, pengaturan pencarian, konfigurasi
  LLM, dan detail teknis ada di halaman **Pengaturan**.
- Percakapan multi-turn (chatbot mengingat beberapa pertanyaan sebelumnya).
- Jawaban streaming agar terasa responsif.
- Mode ekstraktif: tetap menjawab dari kutipan dokumen walaupun LLM/API key
  belum tersedia atau sedang gagal.
- Sapaan dan pertanyaan umum ditangani tanpa memanggil API.
- Pencarian hybrid:
  - Dense: `intfloat/multilingual-e5-small` + FAISS.
  - Sparse: BM25 (`rank-bm25`).
  - Pencarian dense pada pertanyaan asli dan pertanyaan yang diperluas.
  - Perluasan kueri dengan sinonim istilah akademik (mis. "menyelesaikan
    studi" → kelulusan/yudisium).
  - Penggabungan: Reciprocal Rank Fusion (RRF) atas dense asli, dense
    diperluas, BM25, kecocokan judul dokumen, dan reranker supaya hasil lebih
    stabil.
  - Reranking: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
  - Lima potongan terbaik selalu dipertahankan, lalu potongan bersebelahan
    ikut disertakan agar pasal yang terpotong antar chunk tetap terbaca utuh.
- Unduhan Google Drive/URL langsung dengan fallback, ekstraksi PDF, dan OCR
  opsional (Tesseract).
- Evaluasi manual 1–5 di halaman tersendiri.

## Struktur

```
app.py                  UI Streamlit Nusa Akademika, percakapan, dan alat evaluasi
assets/style.css        tema, komponen visual, dan aturan responsif
.streamlit/config.toml  tema Streamlit (warna, font, toolbar minimal)
build_index.py          unduh, ekstrak, chunking, embedding, simpan indeks
config.py               semua pengaturan dan path
src/loader.py           unduh PDF dan ekstraksi teks/OCR
src/rag.py              retrieval, reranking, prompt, LLM, fallback ekstraktif
dataset_20_dokumen_resmi_UNM.csv   metadata 20 dokumen
data/documents/         PDF dokumen (NN.pdf)
indexes/                chunks.json, report.json, dense.faiss, meta.json
evaluation/             pertanyaan evaluasi dan hasil evaluasi manual
```

## Menjalankan (Windows, Python 3.10–3.13)

Dari folder proyek:

```powershell
# 1. Buat virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Instal dependensi (torch CPU lebih ringan)
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Siapkan konfigurasi
copy .env.example .env
# lalu edit .env dan isi LLM_API_KEY

# 4. Cek unduhan, lalu bangun indeks
.\.venv\Scripts\python.exe build_index.py --check
.\.venv\Scripts\python.exe build_index.py

# 5. Jalankan chatbot
.\.venv\Scripts\streamlit.exe run app.py
```

**Cara cepat di Windows:** setelah instalasi selesai, klik dua kali
`Jalankan Chatbot.bat`. Browser akan terbuka otomatis di
`http://localhost:8501`. Tutup jendela terminal untuk menghentikan aplikasi.

Linux/macOS: gunakan `source .venv/bin/activate` dan `python`/`streamlit`
biasa.

## Konfigurasi LLM

Aplikasi memakai API yang kompatibel dengan OpenAI. Contoh Gemini:

```env
LLM_API_KEY=isi_api_key_anda
LLM_MODEL=gemini-3.5-flash-lite
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

Contoh OpenAI:

```env
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=
```

API key, model, dan base URL juga bisa diubah langsung dari halaman
**Pengaturan** (bagian **Konfigurasi LLM**). Nilai di `.env` dipakai bila
kolom pengaturan dikosongkan. Jangan commit file `.env`.

Jika LLM belum diisi atau gagal dihubungi, chatbot otomatis memakai **mode
ekstraktif**: jawaban disusun dari kalimat dokumen yang paling relevan dan
tetap menyertakan sumber. Tidak ada jawaban yang dikarang.

## Menggunakan antarmuka

Saat aplikasi dibuka dan belum ada percakapan, Nusa Akademika menampilkan
welcome screen beserta sepuluh pertanyaan akademik. Klik salah satu kartu
untuk langsung mengirim pertanyaan melalui pipeline retrieval dan generasi
yang sebenarnya. Setelah percakapan dimulai, welcome screen diganti dengan
riwayat percakapan dan tiga chip **Pertanyaan lanjutan** kontekstual di atas
kolom input.

Gunakan kolom input dengan placeholder
**"Tanyakan sesuatu tentang informasi akademik UNM..."** untuk mengajukan
pertanyaan sendiri. Kolom ini tetap menempel di dasar layar, termasuk setelah
kartu pertanyaan atau chip saran diklik. Jawaban muncul secara streaming. Buka
**Referensi dan Sumber Informasi** di bawah jawaban untuk melihat dokumen,
halaman, kategori, dan kutipannya. Tautan **Buka Dokumen** hanya muncul bila
dokumen memiliki URL resmi.

Halaman yang tersedia melalui sidebar:

1. **Percakapan** — tanyakan apa saja tentang UNM. Jawaban muncul secara
   streaming, disertai referensi dan saran pertanyaan lanjutan.
2. **Uji Generasi** — masukkan pertanyaan, lalu klik **Jalankan Uji
   Generasi**. Halaman ini menampilkan potongan dokumen hasil retrieval hybrid
   + reranker, konteks dan prompt yang dikirim ke LLM, jawaban LLM, serta
   jawaban ekstraktif pembanding. Berguna untuk memeriksa apakah kesalahan
   berasal dari pencarian atau dari generasi.
3. **Evaluasi Manual** — memuat pertanyaan dari
   `evaluation/evaluation_questions.json` dan menampilkannya dalam tiga
   bagian: dataset/konfigurasi, pelaksanaan, serta hasil dan metrik. Klik
   **Jalankan Jawaban** untuk mengisi jawaban yang masih kosong (atau centang
   **Timpa jawaban** untuk menjalankan ulang semuanya), lalu isi skor
   **Ketepatan**, **Relevansi sumber**, dan **Kesesuaian konteks** pada tabel.
   Hasil disimpan ke `evaluation/manual_evaluation.csv` dan bisa diunduh.
4. **Pengaturan** — status sistem, pengaturan pencarian (slider Top-K),
   konfigurasi LLM (API key, model, base URL, tes koneksi), detail teknis dan
   daftar dokumen terindeks, serta tombol **Muat Ulang Indeks & Model**. Nilai
   LLM dan Top-K yang diisi di sini tetap dipakai saat berpindah ke halaman
   Percakapan, Uji Generasi, atau Evaluasi Manual.

Sidebar berisi:

- **Identitas aplikasi** — teks **Nusa Akademika** di bagian atas; klik untuk
  kembali ke Percakapan tanpa menghapus riwayat.
- **Percakapan Baru** — tombol utama berwarna primary blue untuk memulai sesi
  baru.
- **Menu** — **Uji Generasi**, **Evaluasi Manual**, dan **Pengaturan**.
- **Riwayat Percakapan** — pertanyaan pada sesi ini, satu baris dengan
  ellipsis; klik untuk membuka percakapan.
- **Hapus percakapan** — mengosongkan sesi saat ini.
- **Identitas bawah** — nama, keterangan singkat, dan versi aplikasi.

Top-K, status sistem, konfigurasi LLM, dan detail teknis sengaja tidak
ditampilkan di sidebar agar tetap ringkas; semuanya tersedia di halaman
**Pengaturan**.

## PDF manual

Jika ada tautan yang gagal diunduh (misalnya karena Google Drive membatasi
kuota atau situs sedang down), simpan PDF-nya secara manual sebagai
`data/documents/NN.pdf`, dengan `NN` adalah nomor pada CSV (contoh `04.pdf`,
`18.pdf`). File `.txt`/`.md` juga didukung untuk catatan tambahan. Setelah itu
jalankan ulang:

```powershell
.\.venv\Scripts\python.exe build_index.py
```

Catatan: dokumen nomor **4 (Program Fast Track)** saat ini belum bisa
diunduh karena tautan resminya menolak akses. Chatbot tetap berjalan dengan
19 dokumen lain dan akan menjawab jujur bila informasi Fast Track yang rinci
tidak ditemukan.

## PDF hasil pindai (OCR)

OCR membutuhkan Tesseract dan data bahasa Indonesia (`ind`). Setelah Tesseract
terpasang, atur `TESSDATA_PREFIX` bila perlu, lalu indeks ulang. OCR bisa
dimatikan dengan `OCR_ENABLED=0` di `.env`.

## Troubleshooting

- **"Indeks belum tersedia"**: jalankan `build_index.py` sampai selesai.
- **Model lambat diakses pertama kali**: model embedding/reranker diunduh ke
  cache Hugging Face. Unduhan berikutnya lebih cepat.
- **`faiss`/`torch` gagal dipasang**: pastikan memakai Python 64-bit 3.10–3.13
  dan venv proyek, bukan Python sistem lain.
- **API key ditolak / model tidak tersedia**: buka halaman **Pengaturan**,
  gunakan tombol **Tes Koneksi LLM**, lalu ganti model. Untuk Gemini, model
  yang tersedia dapat berubah; `gemini-3.5-flash-lite` adalah pilihan yang
  cepat.
- **Jawaban "tidak ditemukan"**: coba kata kunci lain. Jika dokumen memang
  belum terunduh, lihat daftar dokumen di halaman **Pengaturan** dan tambahkan
  PDF manual.
- **Tampilan terasa sempit di smartphone**: sidebar otomatis terlipat. Buka
  melalui tombol panah di kiri atas. Konten utama tampil satu kolom, saran
  pertanyaan melakukan wrapping, dan tidak ada gulir horizontal.

## Evaluasi

Pertanyaan uji ada di `evaluation/evaluation_questions.json`. Isi
`jawaban_acuan` setelah membaca dokumen asli, lalu buka halaman **Evaluasi
Manual** dan klik **Jalankan Jawaban**.

Skala 1–5:

- 5: benar dan lengkap.
- 4: benar, kurang sedikit.
- 3: sebagian benar.
- 2: banyak keliru.
- 1: salah/mengarang.

Nilai juga ketepatan, relevansi sumber (dokumen dan halaman benar), dan
kesesuaian konteks (klaim didukung potongan dokumen). Di catatan, tulis apakah
potongan teratas membantu dan apakah chatbot menolak dengan benar saat
informasi tidak tersedia.
