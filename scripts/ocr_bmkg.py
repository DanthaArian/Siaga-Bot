"""Transkripsi satu kali PDF BMKG berbasis Gemini Vision.

Jalankan dari root proyek: python scripts/ocr_bmkg.py
Hasilnya disimpan per halaman di knowledge/ dan didaftarkan di registry.json.
"""
import base64
import json
import os
from pathlib import Path

import pymupdf
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = BASE_DIR / "BMKG_Buku-Saku-Gempabumi-dan-Tsunami.pdf"
OUTPUT_DIR = BASE_DIR / "knowledge"
REGISTRY_PATH = OUTPUT_DIR / "registry.json"


def load_env() -> None:
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def response_text(response) -> str:
    if isinstance(response.content, str):
        return response.content
    if isinstance(response.content, list):
        return "".join(
            block.get("text", "")
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(response.content)


def main() -> None:
    load_env()
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY belum ditemukan di environment atau .env")
    if not PDF_PATH.exists():
        raise SystemExit(f"PDF tidak ditemukan: {PDF_PATH}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    model = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash-lite", temperature=0)
    document = pymupdf.open(PDF_PATH)
    registry = []

    for page_number, page in enumerate(document, start=1):
        output_path = OUTPUT_DIR / f"bmkg_buku_saku_gempabumi_tsunami_p{page_number:02d}.md"
        if output_path.exists() and output_path.stat().st_size > 100:
            text = output_path.read_text(encoding="utf-8")
        else:
            image = page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False)
            image_b64 = base64.b64encode(image.tobytes("png")).decode("ascii")
            prompt = """Transkripsikan seluruh teks yang terlihat pada halaman buku ini ke Markdown.
Pertahankan judul, tabel, nomor langkah, dan catatan penting. Jangan mengarang teks yang tidak
terlihat. Untuk setiap username, password, alamat email pribadi, token, atau kredensial login
yang tercetak, jangan salin nilainya dan ganti dengan [REDACTED]. Informasi umum seperti URL
resmi BMKG boleh dipertahankan. Keluarkan hanya hasil transkripsi, tanpa komentar tambahan."""
            response = model.invoke([HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ])])
            text = response_text(response).strip()
            output_path.write_text(
                f"# BMKG Buku Saku Gempabumi dan Tsunami — Halaman {page_number}\n\n{text}\n",
                encoding="utf-8",
            )
            print(f"Transkripsi halaman {page_number}/{len(document)} selesai")

        registry.append({
            "path": output_path.relative_to(BASE_DIR).as_posix(),
            "title": f"BMKG Buku Saku Gempabumi dan Tsunami — Halaman {page_number}",
            "page": page_number,
            "source": "BMKG_Buku-Saku-Gempabumi-dan-Tsunami.pdf",
        })

    REGISTRY_PATH.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Registry tersimpan: {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
