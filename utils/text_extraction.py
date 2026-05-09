"""
Modul 1 & 2: Document Acquisition + Text Extraction
====================================================
Mengekstrak teks dari file .docx dan .txt.
Output: raw text, paragraf, kalimat, dan token.
"""

import io
from docx import Document


def read_docx(uploaded_file) -> str:
    """
    Membaca file .docx dan mengembalikan seluruh teks.

    Args:
        uploaded_file: File object dari Streamlit file_uploader atau path string.

    Returns:
        str: Seluruh teks dari dokumen, paragraf dipisahkan newline.
    """
    try:
        if isinstance(uploaded_file, str):
            doc = Document(uploaded_file)
        else:
            doc = Document(io.BytesIO(uploaded_file.read()))

        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        raise ValueError(f"Gagal membaca file .docx: {str(e)}")


def read_txt(uploaded_file) -> str:
    """
    Membaca file .txt dan mengembalikan seluruh teks.

    Args:
        uploaded_file: File object dari Streamlit file_uploader atau path string.

    Returns:
        str: Seluruh teks dari dokumen.
    """
    try:
        if isinstance(uploaded_file, str):
            with open(uploaded_file, "r", encoding="utf-8") as f:
                return f.read()
        else:
            content = uploaded_file.read()
            if isinstance(content, bytes):
                return content.decode("utf-8")
            return content
    except Exception as e:
        raise ValueError(f"Gagal membaca file .txt: {str(e)}")


def extract_text(uploaded_file, filename: str) -> str:
    """
    Router utama — pilih metode ekstraksi berdasarkan ekstensi file.

    Args:
        uploaded_file: File object dari Streamlit.
        filename: Nama file (untuk deteksi ekstensi).

    Returns:
        str: Teks yang diekstrak.
    """
    ext = filename.lower().split(".")[-1]

    if ext == "docx":
        return read_docx(uploaded_file)
    elif ext == "txt":
        return read_txt(uploaded_file)
    else:
        raise ValueError(f"Format file '.{ext}' tidak didukung. Gunakan .docx atau .txt")


def get_paragraphs(text: str) -> list:
    """Memisahkan teks menjadi daftar paragraf."""
    return [p.strip() for p in text.split("\n") if p.strip()]


def get_statistics(text: str) -> dict:
    """
    Menghitung statistik dasar dari teks.

    Returns:
        dict: jumlah karakter, kata, kalimat, paragraf.
    """
    paragraphs = get_paragraphs(text)
    words = text.split()
    # Estimasi kalimat sederhana
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    
    return {
        "jumlah_karakter": len(text),
        "jumlah_kata": len(words),
        "jumlah_kalimat": len(sentences),
        "jumlah_paragraf": len(paragraphs),
    }
