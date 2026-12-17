# SIAGA-Bot

SIAGA-Bot adalah chatbot Streamlit untuk edukasi mitigasi bencana di Indonesia. Aplikasi menggunakan Gemini, LangChain, dan dua sumber pengetahuan resmi: Panduan Mitigasi Bencana Indonesia serta Buku Saku Gempabumi dan Tsunami BMKG.

## Instalasi lokal

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Buat file `.env` di root proyek:

```text
GEMINI_API_KEY=isi_dengan_api_key_gemini
```

File `.env` sudah di-ignore Git dan tidak boleh di-commit.

## OCR buku BMKG

PDF BMKG berupa gambar, sehingga teksnya disiapkan sekali dengan Gemini Vision:

```powershell
python scripts/ocr_bmkg.py
```

Skrip menghasilkan satu Markdown per halaman di `knowledge/` dan `knowledge/registry.json`. Kredensial yang terlihat pada halaman, seperti username/password, diganti menjadi `[REDACTED]`.

## Arsitektur singkat

1. `scripts/ocr_bmkg.py` merender setiap halaman BMKG, mentranskripsikannya dengan Gemini, lalu membuat manifest sumber.
2. `app.py` membaca hanya PDF Panduan Mitigasi dan file Markdown yang tercantum di `knowledge/registry.json`.
3. Teks dipecah menjadi chunk (`chunk_size=1200`, `chunk_overlap=200`) dengan metadata sumber dan halaman.
4. `GoogleGenerativeAIEmbeddings` membuat embedding secara bertahap (batching) dan menyimpannya secara permanen menggunakan **FAISS** di folder `vectorstore/` agar langsung dimuat tanpa memicu batas kuota API.
5. Setiap pertanyaan mengambil lima chunk paling relevan. Enam message terakhir ikut menjadi query retrieval agar pertanyaan lanjutan tetap memiliki konteks.
6. Gemini dapat memanggil `hitung_tas_siaga` atau `gempa_terkini`. Tool gempa mengambil data terbaru dari endpoint resmi BMKG dan mencantumkan waktu kejadian serta sumber.

## Deploy ke Streamlit Community Cloud

1. Push repository ke GitHub (termasuk folder `vectorstore/` dan aset logo).
2. Pilih `app.py` sebagai entry point.
3. Di pengaturan aplikasi, tambahkan secret `GEMINI_API_KEY`.
4. Jangan mengunggah `.env` atau menaruh API key di source code.

Jika API key kosong, kuota Gemini habis, request timeout, atau layanan BMKG tidak tersedia, aplikasi menampilkan pesan yang ramah dan tidak membocorkan secret.
