"""
KBBI Loader
============
Memuat dan memproses data KBBI V dari CSV.
Menyediakan:
- Word list (set semua kata baku KBBI)
- Mapping bentuk tidak baku → bentuk baku
- Kata dasar list
"""

import os
import csv
import re
from functools import lru_cache
from typing import Dict, Set, Optional


# ============================================================
# Cache global — di-load sekali saja
# ============================================================
_kbbi_word_set: Optional[Set[str]] = None
_tidak_baku_map: Optional[Dict[str, str]] = None
_kata_dasar_set: Optional[Set[str]] = None
_word_freq: Optional[Dict[str, int]] = None


def _get_kbbi_path() -> str:
    """Mendapatkan path ke file KBBI CSV."""
    from config import DATA_DIR
    csv_path = os.path.join(DATA_DIR, "kbbi_v (1).csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"File KBBI tidak ditemukan di: {csv_path}\n"
            "Pastikan file 'kbbi_v (1).csv' ada di folder 'data/'."
        )
    return csv_path


def _clean_word(word: str) -> str:
    """Membersihkan kata dari format pelafalan (titik pemisah suku kata)."""
    # Hapus titik pemisah suku kata: "a.ba.di" → "abadi"
    cleaned = word.replace(".", "")
    # Hapus spasi berlebih
    cleaned = cleaned.strip()
    return cleaned.lower()


def load_kbbi_data():
    """
    Memuat data KBBI dari CSV dan membangun:
    1. Set kata baku KBBI
    2. Mapping tidak baku → baku
    3. Set kata dasar

    Data di-cache setelah pertama kali di-load.
    """
    global _kbbi_word_set, _tidak_baku_map, _kata_dasar_set

    if _kbbi_word_set is not None:
        return  # Sudah di-load

    csv_path = _get_kbbi_path()

    word_set = set()
    tidak_baku_map = {}
    kata_dasar_set = set()

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nama = row.get("nama", "").strip()
            key = row.get("key", "").strip()
            kata_dasar = row.get("kata_dasar", "").strip()
            bentuk_tidak_baku = row.get("bentuk_tidak_baku", "").strip()

            # Skip entri yang bukan kata (frasa panjang, peribahasa, dll)
            if not nama or len(nama) > 50:
                continue

            # Bersihkan nama dari format pelafalan
            clean_nama = _clean_word(nama)

            # Tambahkan ke word set jika berupa kata tunggal atau kata majemuk pendek
            if clean_nama and len(clean_nama) > 1:
                word_set.add(clean_nama)

            # Tambahkan key juga
            if key:
                clean_key = key.lower().strip()
                if clean_key and len(clean_key) > 1:
                    word_set.add(clean_key)

            # Proses kata dasar
            if kata_dasar:
                for kd in kata_dasar.split(","):
                    kd_clean = kd.strip().lower()
                    # Hapus nomor di dalam kurung: "awan (1)" → "awan"
                    kd_clean = re.sub(r'\s*\(\d+\)\s*', '', kd_clean).strip()
                    if kd_clean and len(kd_clean) > 1:
                        kata_dasar_set.add(kd_clean)
                        word_set.add(kd_clean)

            # Proses bentuk tidak baku → mapping ke bentuk baku
            if bentuk_tidak_baku:
                # Bisa berisi beberapa varian, pisahkan dengan koma
                for btb in bentuk_tidak_baku.split(","):
                    btb_clean = btb.strip().lower()
                    # Hapus tanda kutip dan format khusus
                    btb_clean = btb_clean.strip('"').strip("'").strip()
                    if btb_clean and len(btb_clean) > 1 and btb_clean != clean_nama:
                        tidak_baku_map[btb_clean] = clean_nama

    # Filter word_set: hapus entri yang dimulai dengan tanda (-), tanda baca, dll
    word_set = {
        w for w in word_set
        if w and not w.startswith("-") and not w.startswith("(")
        and len(w) > 1 and w.isalpha()
    }

    # Memperkaya Word Set dengan dataset SPECIL/BIndo_output (Kata dari kalimat_awal)
    try:
        from config import DATA_DIR
        import glob
        import pandas as pd
        
        bindo_files = glob.glob(os.path.join(DATA_DIR, "*BIndo_output*.csv"))
        bindo_files.extend(glob.glob(os.path.join(DATA_DIR, "*bindo_output*.csv")))
        bindo_files = list(set(bindo_files))
        
        added_from_bindo = 0
        for bindo_path in bindo_files:
            try:
                df_bindo = pd.read_csv(bindo_path, on_bad_lines='skip', low_memory=False)
                if 'kalimat_awal' in df_bindo.columns:
                    for text in df_bindo['kalimat_awal'].dropna():
                        # Pecah menjadi kata, bersihkan, dan tambahkan ke word_set
                        words = re.findall(r'\b[a-zA-Z]{2,}\b', str(text).lower())
                        for w in words:
                            if w not in word_set:
                                word_set.add(w)
                                added_from_bindo += 1
            except Exception as e:
                print(f"[KBBI Loader] Error membaca dataset {os.path.basename(bindo_path)}: {e}")
        
        if added_from_bindo > 0:
            print(f"[KBBI Loader] Berhasil menambahkan {added_from_bindo} kata unik tambahan dari dataset SPECIL/BIndo ke dalam kamus valid.")
    except Exception as e:
        print(f"[KBBI Loader] Gagal memuat dataset BIndo: {e}")

    # Tambahkan kata-kata umum yang mungkin tidak ada di KBBI
    common_words = {
        "yang", "dan", "di", "ini", "itu", "dengan", "untuk", "pada",
        "adalah", "dari", "dalam", "tidak", "akan", "ke", "juga",
        "sudah", "bisa", "ada", "mereka", "telah", "saya", "kami",
        "kita", "dia", "ia", "oleh", "setelah", "agar", "tetapi",
        "namun", "bahwa", "jika", "bila", "saat", "ketika", "atau",
        "maupun", "sehingga", "karena", "sebab", "maka", "lalu",
        "kemudian", "sebelum", "sesudah", "antara", "melalui",
        "terhadap", "tentang", "seperti", "sebagai", "bagi",
        "secara", "dapat", "harus", "perlu", "sangat", "lebih",
        "paling", "banyak", "sedikit", "semua", "setiap", "tiap",
        "beberapa", "sering", "selalu", "pernah", "belum", "masih",
        "sedang", "begitu", "demikian",
    }
    word_set.update(common_words)

    _kbbi_word_set = word_set
    _tidak_baku_map = tidak_baku_map
    _kata_dasar_set = kata_dasar_set

    print(f"[KBBI Loader] Loaded: {len(word_set)} kata baku, "
          f"{len(tidak_baku_map)} mapping tidak baku, "
          f"{len(kata_dasar_set)} kata dasar")


def get_word_set() -> Set[str]:
    """Mendapatkan set semua kata baku KBBI."""
    load_kbbi_data()
    return _kbbi_word_set


def get_tidak_baku_map() -> Dict[str, str]:
    """Mendapatkan mapping bentuk tidak baku → bentuk baku."""
    load_kbbi_data()
    return _tidak_baku_map


def get_kata_dasar_set() -> Set[str]:
    """Mendapatkan set semua kata dasar."""
    load_kbbi_data()
    return _kata_dasar_set


def is_valid_word(word: str) -> bool:
    """Cek apakah kata ada di KBBI."""
    load_kbbi_data()
    return word.lower() in _kbbi_word_set


def get_baku_form(word: str) -> Optional[str]:
    """
    Mendapatkan bentuk baku dari kata tidak baku.
    Return None jika kata sudah baku atau tidak ditemukan.
    """
    load_kbbi_data()
    word_lower = word.lower()
    if word_lower in _tidak_baku_map:
        return _tidak_baku_map[word_lower]
    return None


def get_stats() -> dict:
    """Mendapatkan statistik data KBBI yang sudah di-load."""
    load_kbbi_data()
    return {
        "total_kata_baku": len(_kbbi_word_set),
        "total_mapping_tidak_baku": len(_tidak_baku_map),
        "total_kata_dasar": len(_kata_dasar_set),
    }


# ============================================================
# Word Frequency dari wn-ind-def.tab
# ============================================================

def _load_word_freq():
    """
    Memuat frekuensi kata dari wn-ind-def.tab (Indonesian WordNet).
    Menghitung seberapa sering setiap kata muncul dalam definisi.
    Kata yang sering muncul = kata umum dalam bahasa Indonesia.
    """
    global _word_freq

    if _word_freq is not None:
        return

    from config import DATA_DIR
    wn_path = os.path.join(DATA_DIR, "wn-ind-def.tab")

    freq = {}

    if not os.path.exists(wn_path):
        print(f"[KBBI Loader] wn-ind-def.tab tidak ditemukan, skip frekuensi kata")
        _word_freq = freq
        return

    try:
        with open(wn_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    definition = parts[2]
                    words = definition.split()
                    for w in words:
                        clean = re.sub(r"[^a-zA-Z]", "", w).lower()
                        if len(clean) >= 2 and clean.isalpha():
                            freq[clean] = freq.get(clean, 0) + 1

        print(f"[KBBI Loader] Word frequency loaded: {len(freq)} kata unik dari wn-ind-def.tab")
    except Exception as e:
        print(f"[KBBI Loader] Error loading word freq: {e}")

    _word_freq = freq


def get_word_freq() -> Dict[str, int]:
    """Mendapatkan dictionary frekuensi kata."""
    _load_word_freq()
    return _word_freq


def get_word_frequency(word: str) -> int:
    """Mendapatkan frekuensi sebuah kata. Return 0 jika tidak ditemukan."""
    _load_word_freq()
    return _word_freq.get(word.lower(), 0)
