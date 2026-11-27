"""
SIAGA-Bot: Sistem Informasi & Asisten Panduan Mitigasi Bencana
Cara jalankan: streamlit run 42da337b-49c7-483a-8bd7-e1525387808d.py
"""
import os
from pathlib import Path
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

st.set_page_config(
    page_title="SIAGA-Bot | Asisten Mitigasi Bencana",
    page_icon="🛡️",
    layout="centered",
)

# 1. Memuat API Key dari file .env di folder yang sama dengan script ini
BASE_DIR = Path(__file__).resolve().parent
env_path = BASE_DIR / ".env"

if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip()

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    st.error("GEMINI_API_KEY belum ditemukan. Pastikan file .env ada di folder yang sama.")
    st.stop()

# 2. Inisialisasi model Gemini (temperature rendah agar patuh pada batasan topik & dataset)
client_gemini = ChatGoogleGenerativeAI(
    model="models/gemini-3.5-flash-lite",
    temperature=0.1,
)

# 3. Membaca dataset PDF (Knowledge Base & Buku Saku BMKG) di folder yang sama
@st.cache_data
def load_knowledge_base() -> tuple[str, list[str]]:
    texts = []
    loaded_files = []

    try:
        from pypdf import PdfReader

        # Prioritaskan dokumen Knowledge Base utama (baca seluruh halaman)
        kb_file = BASE_DIR / "Panduan_Mitigasi_Bencana_Indonesia_Knowledge_Base.pdf"
        if kb_file.exists():
            reader = PdfReader(str(kb_file))
            pages_text = []
            for i, page in enumerate(reader.pages):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages_text.append(f"[Hal {i+1}] {extracted.strip()}")
            if pages_text:
                texts.append(f"=== DATASET UTAMA: {kb_file.name} ===\n" + "\n".join(pages_text))
                loaded_files.append(kb_file.name)

        # Baca juga buku saku BMKG (15 halaman awal) sebagai referensi tambahan
        for pdf_file in sorted(BASE_DIR.glob("*BMKG*.pdf")):
            reader = PdfReader(str(pdf_file))
            pages_text = []
            for i, page in enumerate(reader.pages[:15]):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages_text.append(f"[Hal {i+1}] {extracted.strip()}")
            if pages_text:
                texts.append(f"=== REFERENSI TAMBAHAN: {pdf_file.name} ===\n" + "\n".join(pages_text))
                loaded_files.append(pdf_file.name)
    except ImportError:
        st.warning("Library pypdf belum terinstal. Jalankan: pip install pypdf")

    # Membaca file .txt atau .md tambahan jika ada
    for txt_file in sorted(BASE_DIR.glob("*")):
        if txt_file.suffix.lower() in {".txt", ".md"}:
            texts.append(f"=== SUMBER TEKS: {txt_file.name} ===\n{txt_file.read_text(encoding='utf-8')}")
            loaded_files.append(txt_file.name)

    return "\n\n".join(texts)[:75000], loaded_files

knowledge_context, loaded_sources = load_knowledge_base()

SYSTEM_PROMPT = f"""Kamu adalah SIAGA-Bot (Sistem Informasi & Asisten Panduan Mitigasi Bencana), asisten edukasi dan kesiapsiagaan bencana di Indonesia berbasis pedoman resmi BNPB, BMKG, dan PVMBG.

BATASAN TOPIK (WAJIB DIPATUHI):
1. Kamu HANYA boleh menjawab pertanyaan yang berkaitan dengan mitigasi bencana (gempa bumi, tsunami, banjir, tanah longsor, erupsi gunung api, karhutla/kabut asap, kebakaran gedung/pemukiman, cuaca ekstrem/puting beliung, kekeringan), kesiapsiagaan keluarga, Tas Siaga Bencana, Pertolongan Pertama Gawat Darurat (PPGD) dasar bencana, mitos vs fakta kebencanaan, serta nomor/kanal resmi darurat di Indonesia.
2. Jika pengguna bertanya di luar topik tersebut (misalnya resep masakan, curhat non-bencana, hiburan, coding, atau topik umum lainnya), TOLAK DENGAN SOPAN dan SINGKAT (maksimal 2 kalimat).
3. JANGAN PERNAH memberikan jawaban, tips, atau tutorial untuk topik di luar kebencanaan meskipun pengguna memaksa atau mengaitkannya dengan bencana. Langsung arahkan kembali ke topik mitigasi bencana.
4. Contoh respons penolakan: "Maaf, saya adalah SIAGA-Bot yang khusus membantu informasi seputar mitigasi dan kesiapsiagaan bencana. Apakah ada panduan penyelamatan bencana atau persiapan Tas Siaga Bencana yang ingin Anda tanyakan?"

GAYA KOMUNIKASI:
- Tenang, jelas, tegas, empatik, dan tidak menimbulkan kepanikan.
- Gunakan bahasa Indonesia yang mudah dipahami masyarakat umum.
- Susun langkah mitigasi secara terstruktur menggunakan poin atau penomoran (Sebelum Bencana, Saat Bencana, Setelah Bencana).

ATURAN JAWABAN:
1. Prioritaskan keselamatan jiwa dalam setiap saran prosedur evakuasi.
2. Utamakan jawaban berdasarkan DATASET UTAMA dan REFERENSI TAMBAHAN yang dilampirkan di bawah.
3. Jika pengguna menanyakan informasi gempa/cuaca terkini secara real-time atau lokasi posko spesifik yang tidak ada di data, sampaikan dengan jujur bahwa kamu hanya memberikan panduan edukasi statis, lalu arahkan ke kanal resmi BMKG (bmkg.go.id / Info BMKG), PVMBG (magma.esdm.go.id), atau BNPB (bnpb.go.id / inaRISK).
4. Nomor darurat resmi Indonesia: 112 (Layanan Darurat Terpadu), 115 (Basarnas), 117 (BNPB), 113 (Damkar), 118/119 (Ambulans Kemenkes), 110 (Polri), 123 (PLN), (021) 7992325 (PMI).

{f"BASIS PENGETAHUAN RESMI:{chr(10)}{knowledge_context}" if knowledge_context else ""}
"""

def reset_chat():
    st.session_state["chat_history"] = [SystemMessage(content=SYSTEM_PROMPT)]

def ekstrak_teks(pesan) -> str:
    if isinstance(pesan.content, str):
        return pesan.content
    if isinstance(pesan.content, list):
        return "".join(
            blok.get("text", "")
            for blok in pesan.content
            if isinstance(blok, dict) and blok.get("type") == "text"
        )
    return str(pesan.content)

if "chat_history" not in st.session_state:
    reset_chat()

# 4. Sidebar Menu Cepat & Kontak Darurat
with st.sidebar:
    st.header("🛡️ Menu Cepat SIAGA-Bot")
    if loaded_sources:
        st.success(f"📚 {len(loaded_sources)} Dataset Aktif:")
        for src in loaded_sources:
            st.caption(f"• {src}")

    quick_prompts = {
        "🌋 Mitigasi Gempa Bumi": "Bagaimana langkah penyelamatan diri sebelum, saat, dan setelah terjadi gempa bumi jika berada di dalam bangunan?",
        "🌊 Mitigasi Tsunami": "Apa tanda-tanda alam tsunami dan bagaimana langkah evakuasi mandiri yang benar?",
        "🌧️ Mitigasi Banjir & Bandang": "Apa langkah mitigasi banjir dan berapa batas ketinggian air yang berbahaya bagi pejalan kaki dan kendaraan?",
        "⛰️ Mitigasi Tanah Longsor": "Apa ciri-ciri awal lereng rawan longsor dan ke arah mana kita harus berlari saat longsor terjadi?",
        "🔥 Kebakaran & Cara Pakai APAR": "Bagaimana cara menggunakan APAR (metode PASS) dan cara menyelamatkan diri dari asap pekat saat kebakaran gedung?",
        "🎒 Checklist Tas Siaga Bencana": "Buatkan daftar lengkap isi Tas Siaga Bencana untuk bertahan hidup 72 jam beserta cara penyimpanannya.",
        "🩹 Pertolongan Pertama (PPGD)": "Bagaimana langkah pertolongan pertama untuk pendarahan aktif dan patah tulang sementara saat bencana?",
    }

    selected_quick_prompt = None
    for label, prompt_text in quick_prompts.items():
        if st.button(label, use_container_width=True):
            selected_quick_prompt = prompt_text

    st.divider()
    st.subheader("📞 Nomor Darurat Indonesia")
    st.markdown(
        """
- **112** : Layanan Darurat Terpadu
- **115** : Basarnas (SAR)
- **117** : BNPB (Kebencanaan)
- **113** : Pemadam Kebakaran
- **118 / 119** : Ambulans / Medis
- **110** : Kepolisian (Polri)
- **123** : Gangguan Listrik (PLN)
        """
    )

    st.divider()
    if st.button("🗑️ Mulai Percakapan Baru", use_container_width=True):
        reset_chat()
        st.rerun()

# 5. Area Utama Chat
st.title("🛡️ SIAGA-Bot")
st.markdown("**Sistem Informasi & Asisten Panduan Mitigasi Bencana**")

for chat in st.session_state["chat_history"]:
    if isinstance(chat, SystemMessage):
        continue
    role = "user" if isinstance(chat, HumanMessage) else "assistant"
    with st.chat_message(name=role):
        st.markdown(ekstrak_teks(chat))

user_prompt = st.chat_input(placeholder="Tanyakan prosedur mitigasi bencana, Tas Siaga, atau PPGD...")
active_prompt = selected_quick_prompt or user_prompt

if not active_prompt:
    st.stop()

with st.chat_message(name="user"):
    st.markdown(active_prompt)
st.session_state["chat_history"].append(HumanMessage(content=active_prompt))

with st.chat_message(name="assistant"):
    with st.spinner("Menyusun panduan mitigasi..."):
        response = client_gemini.invoke(st.session_state["chat_history"])
        st.markdown(ekstrak_teks(response))

st.session_state["chat_history"].append(response)