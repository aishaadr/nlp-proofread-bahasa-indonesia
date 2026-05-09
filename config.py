"""
Konfigurasi dan konstanta untuk sistem koreksi dokumen akademik.
"""
import os

# ============================================================
# Path & Directory
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Pastikan direktori ada
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# File Settings
# ============================================================
SUPPORTED_EXTENSIONS = [".docx", ".txt"]
MAX_FILE_SIZE_MB = 10

# ============================================================
# Pipeline Settings
# ============================================================
ACCURACY_THRESHOLD = 0.80  # Minimum accuracy threshold (80%)

# IndoBERT Settings
INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
CONTEXT_VALIDATION_THRESHOLD = 0.3  # Minimum confidence setelah validasi IndoBERT

# ============================================================
# Error Types
# ============================================================
ERROR_TYPES = {
    "NON_STANDARD": "Kata Tidak Baku",
    "TYPO": "Typo",
    "EYD_VIOLATION": "Pelanggaran EYD",
    "GRAMMAR": "Kesalahan Tata Bahasa",
}

# ============================================================
# Correction Methods (untuk tracking)
# ============================================================
CORRECTION_METHODS = {
    "LEVENSHTEIN": "Levenshtein Distance + Typo Dataset",
    "LEXICAL_NORM": "Lexical Normalization Dictionary",
    "RULE_BASED": "Regex + Rule-based",
    "EYD_RULES": "EYD V Rules",
    "INDOBERT_VALIDATED": "IndoBERT Context Validation",
}

# ============================================================
# UI Settings
# ============================================================
APP_TITLE = "Sistem Koreksi Dokumen Akademik"
APP_DESCRIPTION = (
    "Sistem otomatis untuk mendeteksi dan mengoreksi kesalahan penulisan "
    "pada dokumen akademik berbahasa Indonesia."
)
APP_ICON = "📝"
