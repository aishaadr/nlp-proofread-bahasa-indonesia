"""
Modul 6: Context Validation
============================
IndoBERT diintegrasikan untuk scoring & ranking kandidat koreksi.

Menggunakan IndoBERT (indobenchmark/indobert-base-p1) sebagai Masked Language Model
untuk memvalidasi apakah koreksi sesuai konteks kalimat.

Mekanisme:
1. Mask kata asli di kalimat
2. Hitung probabilitas kata koreksi vs kata asli
3. Jika koreksi lebih probable dalam konteks -> confidence naik
4. Filter koreksi dengan confidence rendah
"""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# ============================================================
# Global cache untuk model -- load sekali saja
# ============================================================
_fill_mask_pipeline = None
_tokenizer = None
_model_loaded = False
_model_error = None


def _load_model():
    """
    Load IndoBERT fill-mask pipeline (cached).
    Menggunakan indobenchmark/indobert-base-p1 sebagai MLM.
    """
    global _fill_mask_pipeline, _tokenizer, _model_loaded, _model_error

    if _model_loaded:
        return _fill_mask_pipeline

    if _model_error:
        return None

    try:
        from config import INDOBERT_MODEL
        from transformers import pipeline, AutoTokenizer

        print(f"[Context Validation] Loading IndoBERT: {INDOBERT_MODEL}...")

        _tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL)
        _fill_mask_pipeline = pipeline(
            "fill-mask",
            model=INDOBERT_MODEL,
            tokenizer=_tokenizer,
            top_k=50,
        )

        _model_loaded = True
        print("[Context Validation] IndoBERT loaded successfully!")
        return _fill_mask_pipeline

    except Exception as e:
        _model_error = str(e)
        logger.error(f"Failed to load IndoBERT: {e}")
        print(f"[Context Validation] Gagal load IndoBERT: {e}")
        return None


def _get_word_score(sentence: str, target_word: str, position_word: str,
                    pipe, tokenizer) -> float:
    """
    Hitung probabilitas sebuah kata di posisi tertentu dalam kalimat
    menggunakan IndoBERT fill-mask pipeline.

    Args:
        sentence: Kalimat asli.
        target_word: Kata yang akan di-score.
        position_word: Kata di posisi mask (untuk mencari posisi).
        pipe: fill-mask pipeline.
        tokenizer: IndoBERT tokenizer.

    Returns:
        float: Skor probabilitas (0-1).
    """
    try:
        mask_token = tokenizer.mask_token

        # Ganti kata target dengan [MASK]
        masked_sentence = sentence.replace(position_word, mask_token, 1)

        # Jika tidak berhasil di-mask, return skor netral
        if mask_token not in masked_sentence:
            return 0.5

        # Jalankan fill-mask pipeline
        results = pipe(masked_sentence)

        # Cari skor untuk target_word
        target_lower = target_word.lower()
        for result in results:
            token_str = result["token_str"].strip().lower()
            if token_str == target_lower:
                return result["score"]

        # Jika kata tidak ditemukan di top-k, coba partial match
        for result in results:
            token_str = result["token_str"].strip().lower()
            if target_lower.startswith(token_str) or token_str.startswith(target_lower):
                return result["score"] * 0.5  # Skor partial

        # Kata tidak ditemukan sama sekali -- skor minimal
        return 0.01

    except Exception as e:
        logger.warning(f"Error computing score for '{target_word}': {e}")
        return 0.5


def validate_context(corrections: list, sentences: list,
                     progress_callback=None) -> list:
    """
    Validasi konteks dengan IndoBERT.

    Untuk setiap koreksi:
    1. Mask kata asli di kalimat
    2. Hitung skor untuk kata koreksi dan kata asli
    3. Bandingkan skor keduanya
    4. Update confidence berdasarkan perbandingan skor
    5. Filter koreksi yang confidence-nya terlalu rendah

    Args:
        corrections: Daftar CorrectionItem dari correction module.
        sentences: Daftar kalimat asli.
        progress_callback: Opsional callable(current, total) untuk progress.

    Returns:
        list[CorrectionItem]: Koreksi yang sudah divalidasi & di-ranking.
    """
    pipe = _load_model()

    # Fallback jika model gagal load -- return apa adanya
    if pipe is None:
        logger.warning("IndoBERT not available, returning corrections as-is")
        return corrections

    from config import CONTEXT_VALIDATION_THRESHOLD

    validated = []
    total = len(corrections)

    for i, correction in enumerate(corrections):
        # Progress callback
        if progress_callback:
            progress_callback(i + 1, total)

        try:
            # Pastikan sentence_index valid
            if correction.sentence_index >= len(sentences):
                correction.applied = True
                validated.append(correction)
                continue

            sentence = sentences[correction.sentence_index]

            # Skip jika kata koreksi mengandung spasi (multi-word correction
            # seperti "di mana") -- sulit di-mask, langsung accept
            if " " in correction.corrected_word:
                correction.applied = True
                validated.append(correction)
                continue

            # Hitung skor kata koreksi di posisi kata asli
            correction_score = _get_word_score(
                sentence, correction.corrected_word,
                correction.original_word, pipe, _tokenizer
            )

            # Hitung skor kata asli di posisi sendiri
            original_score = _get_word_score(
                sentence, correction.original_word,
                correction.original_word, pipe, _tokenizer
            )

            # Hitung rasio: seberapa lebih baik koreksi dibanding asli
            if original_score > 0:
                improvement_ratio = correction_score / (original_score + 1e-10)
            else:
                improvement_ratio = 1.0

            # Update confidence berdasarkan validasi konteks
            base_confidence = correction.confidence

            if improvement_ratio > 1.0:
                # Koreksi lebih baik dari asli -> naikkan confidence
                boost = min(0.15, (improvement_ratio - 1.0) * 0.1)
                new_confidence = min(1.0, base_confidence + boost)
            elif improvement_ratio > 0.5:
                # Koreksi sedikit lebih buruk -> sedikit turunkan
                new_confidence = base_confidence * 0.9
            else:
                # Koreksi jauh lebih buruk -> turunkan signifikan
                new_confidence = base_confidence * 0.6

            correction.confidence = round(new_confidence, 3)
            correction.applied = new_confidence >= CONTEXT_VALIDATION_THRESHOLD

            if correction.applied:
                validated.append(correction)
            else:
                logger.info(
                    f"Filtered out: '{correction.original_word}' -> "
                    f"'{correction.corrected_word}' (conf: {new_confidence:.3f})"
                )

        except Exception as e:
            logger.warning(f"Error validating correction: {e}")
            # Pada error, tetap masukkan koreksi (safe fallback)
            correction.applied = True
            validated.append(correction)

    # Sort berdasarkan confidence (descending)
    validated.sort(key=lambda c: c.confidence, reverse=True)

    print(f"[Context Validation] Validated {len(validated)}/{total} corrections")
    return validated


def get_validation_status() -> dict:
    """Mengembalikan status modul validasi konteks."""
    global _model_loaded, _model_error

    if _model_loaded:
        status = "Aktif (IndoBERT loaded)"
    elif _model_error:
        status = f"Error: {_model_error[:80]}"
    else:
        status = "Belum di-load (akan load saat pipeline dijalankan)"

    return {
        "model": "IndoBERT (indobenchmark/indobert-base-p1)",
        "status": status,
        "loaded": _model_loaded,
        "description": (
            "Modul ini menggunakan IndoBERT untuk melakukan "
            "context-aware scoring dan ranking terhadap kandidat koreksi."
        ),
    }
