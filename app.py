"""SIAGA-Bot: chatbot edukasi mitigasi bencana berbasis RAG dan Gemini."""
import json
import os
import time
from pathlib import Path

import requests
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="SIAGA-Bot | Asisten Mitigasi Bencana", page_icon="logosiagabot.jpeg", layout="centered")

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] img,
    [data-testid="stImage"] img {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
OCR_REGISTRY_PATH = BASE_DIR / "knowledge" / "registry.json"
PRIMARY_PDF = BASE_DIR / "Panduan_Mitigasi_Bencana_Indonesia_Knowledge_Base.pdf"
BMKG_URL = "https://data.bmkg.go.id/DataMKG/TEWS/autogempa.json"


def load_local_env() -> None:
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


load_local_env()
gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not gemini_api_key:
    st.error("🔑 API Key Gemini belum tersedia. Tambahkan GEMINI_API_KEY di Secrets Streamlit atau file .env lokal.")
    st.stop()


def response_text(message) -> str:
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        return "".join(
            block.get("text", "")
            for block in message.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(message.content)


def format_dataset_name(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").replace("-", " ")


def registered_documents() -> list[Document]:
    """Muat hanya sumber yang masuk daftar eksplisit/manifest, bukan semua file folder."""
    documents = []
    if PRIMARY_PDF.exists():
        from pypdf import PdfReader

        reader = PdfReader(str(PRIMARY_PDF))
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(Document(
                    page_content=text,
                    metadata={"source": PRIMARY_PDF.name, "title": "Panduan Mitigasi Bencana Indonesia", "page": page_number},
                ))

    if OCR_REGISTRY_PATH.exists():
        registry = json.loads(OCR_REGISTRY_PATH.read_text(encoding="utf-8"))
        for item in registry:
            relative_path = Path(item["path"])
            source_path = (BASE_DIR / relative_path).resolve()
            if BASE_DIR not in source_path.parents or source_path.suffix.lower() != ".md" or not source_path.exists():
                continue
            documents.append(Document(
                page_content=source_path.read_text(encoding="utf-8"),
                metadata={
                    "source": item.get("source", "BMKG"),
                    "title": item.get("title", source_path.stem),
                    "page": item.get("page", "?"),
                },
            ))
    return documents


def chunk_documents(documents: list[Document], chunk_size: int = 1200, chunk_overlap: int = 200) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


@st.cache_resource(show_spinner="Memuat indeks pengetahuan...")
def build_vector_store() -> tuple[FAISS, tuple[str, ...]]:
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore_path = str(BASE_DIR / "vectorstore")
    if os.path.exists(vectorstore_path):
        vector_store = FAISS.load_local(
            vectorstore_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        sources = tuple(sorted({
            doc.metadata["source"]
            for doc in vector_store.docstore._dict.values()
            if "source" in doc.metadata
        }))
        return vector_store, sources

    documents = registered_documents()
    if not documents:
        raise RuntimeError("Dokumen terdaftar belum tersedia.")
    chunks = chunk_documents(documents, chunk_size=1200, chunk_overlap=200)

    batch_size = 40
    vector_store = FAISS.from_documents(chunks[:batch_size], embeddings)
    for start in range(batch_size, len(chunks), batch_size):
        time.sleep(65)
        batch = chunks[start:start + batch_size]
        vector_store.add_documents(batch)

    vector_store.save_local(vectorstore_path)
    return vector_store, tuple(sorted({doc.metadata["source"] for doc in documents}))


vector_store = None
loaded_sources = ()
try:
    vector_store, loaded_sources = build_vector_store()
except Exception as error:
    st.error(f"📚 Basis pengetahuan belum dapat dimuat. Coba muat ulang halaman. Detail: {error}")
    st.stop()


@tool
def hitung_tas_siaga(jumlah_orang: int, jumlah_hari: int, bayi: int = 0, lansia: int = 0) -> str:
    """Hitung kebutuhan dasar Tas Siaga Bencana untuk jumlah orang dan hari tertentu."""
    if min(jumlah_orang, jumlah_hari, bayi, lansia) < 0 or bayi + lansia > jumlah_orang:
        return "Input tidak valid: semua jumlah tidak boleh negatif dan bayi+lansia tidak boleh melebihi jumlah orang."
    return json.dumps({
        "orang": jumlah_orang,
        "hari": jumlah_hari,
        "air_minum_liter_minimal": jumlah_orang * jumlah_hari * 2,
        "porsi_makanan_minimal": jumlah_orang * jumlah_hari,
        "perlengkapan_tambahan": {
            "paket_bayi": bayi,
            "paket_lansia": lansia,
            "catatan": "Siapkan obat rutin, dokumen penting, lampu, peluit, P3K, dan kebutuhan khusus tiap anggota keluarga.",
        },
    }, ensure_ascii=False)


@tool
def gempa_terkini() -> str:
    """Ambil gempa terbaru dari layanan resmi BMKG."""
    try:
        response = requests.get(BMKG_URL, timeout=8)
        response.raise_for_status()
        gempa = response.json()["Infogempa"]["gempa"]
        return json.dumps({
            "sumber": "BMKG",
            "url": BMKG_URL,
            "waktu_kejadian": f"{gempa.get('Tanggal', '-')}, {gempa.get('Jam', '-')}",
            "wilayah": gempa.get("Wilayah", "-"),
            "magnitudo": gempa.get("Magnitude", "-"),
            "kedalaman": gempa.get("Kedalaman", "-"),
            "potensi": gempa.get("Potensi", "-"),
        }, ensure_ascii=False)
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        return f"Data gempa BMKG sedang tidak dapat diakses. Sampaikan dengan jujur kepada pengguna dan sarankan membuka situs BMKG. (detail teknis: {error})"


TOOLS = [hitung_tas_siaga, gempa_terkini]
client_gemini = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite", temperature=0.1).bind_tools(TOOLS)

SYSTEM_PROMPT = """Kamu adalah SIAGA-Bot, asisten edukasi mitigasi bencana di Indonesia.

Hanya jawab topik gempa, tsunami, banjir, longsor, erupsi, karhutla, kebakaran,
cuaca ekstrem, kekeringan, kesiapsiagaan keluarga, Tas Siaga, dan PPGD dasar.
Tolak singkat pertanyaan di luar topik. Gunakan bahasa Indonesia yang tenang, jelas,
empatik, dan terstruktur.

Gunakan konteks RAG yang disediakan untuk setiap pertanyaan. Sertakan sumber dan halaman
dari konteks pada jawaban bila relevan. Jika sumber berbeda pendapat, UTAMAKAN
"Panduan Mitigasi Bencana Indonesia Knowledge Base": saat gempa ketika berkendara,
tetap di dalam kendaraan dan berhenti di tempat aman; saat berada di dalam gedung,
jangan lari keluar ketika guncangan berlangsung, lakukan lindung-di tempat lalu evakuasi
setelah guncangan berhenti dan jalur aman. Jelaskan bahwa ini adalah prioritas SIAGA-Bot.

Untuk kebutuhan Tas Siaga, gunakan tool hitung_tas_siaga bila pengguna meminta hitungan.
Untuk gempa terbaru/terkini, WAJIB gunakan tool gempa_terkini dan cantumkan waktu kejadian
serta sumber BMKG. Jangan lagi mengatakan bahwa bot tidak memiliki informasi real-time.
Jika tool gagal, sampaikan kegagalan secara ramah dan arahkan pengguna ke BMKG.
Nomor darurat: 112, 115, 117, 113, 118/119, 110, dan 123.
"""


def retrieval_query(prompt: str, history: list) -> str:
    recent = []
    for message in history[-6:]:
        if isinstance(message, (HumanMessage, AIMessage)):
            recent.append(response_text(message))
    return "\n".join(recent + [prompt])


def format_citation(title: str, page) -> str:
    page_text = f"Halaman {page}"
    if page_text.lower() in title.lower():
        return title
    return f"{title} — {page_text}"


def retrieve_context(prompt: str, history: list) -> tuple[str, list[str]]:
    results = vector_store.similarity_search(retrieval_query(prompt, history), k=5)
    sources = []
    blocks = []
    seen = set()
    for result in results:
        metadata = result.metadata
        title = metadata.get("title", metadata.get("source", "Dokumen"))
        page = metadata.get("page", "?")
        citation_label = format_citation(title, page)
        if citation_label not in seen:
            sources.append(citation_label)
            seen.add(citation_label)
        blocks.append(f"[Sumber: {citation_label}]\n{result.page_content}")
    return "\n\n---\n\n".join(blocks), sources


def friendly_model_error(error: Exception) -> str:
    text = str(error).lower()
    if "429" in text or "quota" in text or "resource exhausted" in text:
        return "Kuota Gemini sedang habis. Silakan coba lagi nanti atau periksa billing/limit API Gemini."
    if "timeout" in text or "timed out" in text:
        return "Permintaan terlalu lama diproses. Silakan coba lagi dengan pertanyaan yang lebih singkat."
    return "Maaf, SIAGA-Bot sedang mengalami kendala saat memproses pertanyaan. Silakan coba lagi."


def reset_chat() -> None:
    st.session_state["chat_history"] = [SystemMessage(content=SYSTEM_PROMPT)]


if "chat_history" not in st.session_state:
    reset_chat()

with st.sidebar:
    st.image("logosiagabot.jpeg", width=110)
    st.header("🛡️ Menu Cepat SIAGA-Bot")
    st.success(f"📚 {len(loaded_sources)} Dataset Aktif:")
    for src in loaded_sources:
        st.caption(f"• {format_dataset_name(src)}")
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
    st.markdown("""- **112** : Layanan Darurat Terpadu
- **115** : Basarnas (SAR)
- **117** : BNPB (Kebencanaan)
- **113** : Pemadam Kebakaran
- **118 / 119** : Ambulans / Medis
- **110** : Kepolisian (Polri)
- **123** : Gangguan Listrik (PLN)""")
    st.divider()
    if st.button("🗑️ Mulai Percakapan Baru", use_container_width=True):
        reset_chat()
        st.rerun()

col_logo, col_title = st.columns([1, 5], vertical_alignment="center")
with col_logo:
    st.image("logosiagabot.jpeg", width=90)
with col_title:
    st.title("SIAGA-Bot")
    st.markdown("**Sistem Informasi & Asisten Panduan Mitigasi Bencana**")
for chat in st.session_state["chat_history"]:
    if isinstance(chat, (SystemMessage, ToolMessage)):
        continue
    with st.chat_message("user" if isinstance(chat, HumanMessage) else "assistant"):
        st.markdown(response_text(chat))

user_prompt = st.chat_input(placeholder="Tanyakan prosedur mitigasi bencana, Tas Siaga, atau PPGD...")
active_prompt = selected_quick_prompt or user_prompt
if not active_prompt:
    st.stop()

with st.chat_message("user"):
    st.markdown(active_prompt)
st.session_state["chat_history"].append(HumanMessage(content=active_prompt))

with st.chat_message("assistant"):
    with st.spinner("Mencari rujukan dan menyusun panduan mitigasi..."):
        try:
            context, citations = retrieve_context(active_prompt, st.session_state["chat_history"])
            messages = [
                SystemMessage(content=f"{SYSTEM_PROMPT}\n\nKONTEKS RAG UNTUK PERTANYAAN INI:\n{context}"),
                *st.session_state["chat_history"][1:],
            ]
            used_tools = False
            response = client_gemini.invoke(messages)
            for _ in range(3):
                if not getattr(response, "tool_calls", None):
                    break
                used_tools = True
                messages.append(response)
                for tool_call in response.tool_calls:
                    tool_map = {tool.name: tool for tool in TOOLS}
                    selected_tool = tool_map.get(tool_call["name"])
                    result = selected_tool.invoke(tool_call["args"]) if selected_tool else "Tool tidak tersedia."
                    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
                response = client_gemini.invoke(messages)
            answer = response_text(response)
            if not used_tools and citations:
                answer += "\n\n**Sumber rujukan:**\n" + "\n".join(f"- {item}" for item in citations)
            st.markdown(answer)
            st.session_state["chat_history"].append(AIMessage(content=answer))
        except Exception as error:
            friendly = friendly_model_error(error)
            st.error(friendly)
            st.session_state["chat_history"].append(AIMessage(content=friendly))
