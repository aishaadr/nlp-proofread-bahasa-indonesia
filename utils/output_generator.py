"""
Modul 7: Generate Output
=========================
Menghasilkan output:
1. Final revised .docx
2. Annotated .docx (highlight perubahan)
3. Revision summary
"""

import io
import os
from docx import Document
from docx.shared import RGBColor, Pt
from docx.enum.text import WD_COLOR_INDEX
from typing import List


def apply_corrections_to_text(text: str, corrections: list) -> str:
    """
    Menerapkan koreksi ke teks asli.

    Args:
        text: Teks asli.
        corrections: Daftar CorrectionItem.

    Returns:
        str: Teks yang sudah dikoreksi.
    """
    corrected_text = text
    # Sort corrections by position (descending) agar posisi tidak bergeser
    sorted_corrections = sorted(
        corrections,
        key=lambda c: (c.sentence_index, c.position),
        reverse=True,
    )

    for correction in sorted_corrections:
        # Simple string replacement (bisa diperbaiki nanti untuk presisi)
        corrected_text = corrected_text.replace(
            correction.original_word,
            correction.corrected_word,
            1,  # Hanya replace pertama yang ditemukan
        )

    return corrected_text


def generate_revised_docx(original_text: str, corrections: list) -> io.BytesIO:
    """
    Menghasilkan file .docx yang sudah direvisi.

    Args:
        original_text: Teks asli.
        corrections: Daftar CorrectionItem.

    Returns:
        io.BytesIO: File .docx dalam buffer.
    """
    corrected_text = apply_corrections_to_text(original_text, corrections)

    doc = Document()

    # Style
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    # Tambahkan paragraf
    for paragraph in corrected_text.split('\n'):
        if paragraph.strip():
            doc.add_paragraph(paragraph.strip())

    # Save ke buffer
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


def generate_annotated_docx(original_text: str, corrections: list) -> io.BytesIO:
    """
    Menghasilkan file .docx dengan anotasi (highlight perubahan).

    Kata yang dikoreksi ditandai dengan warna merah (asli) dan hijau (koreksi).

    Args:
        original_text: Teks asli.
        corrections: Daftar CorrectionItem.

    Returns:
        io.BytesIO: File .docx dalam buffer.
    """
    doc = Document()

    # Style
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    # Title
    title = doc.add_paragraph()
    title_run = title.add_run("DOKUMEN ANOTASI — Hasil Koreksi")
    title_run.bold = True
    title_run.font.size = Pt(14)
    doc.add_paragraph("")  # spacer

    # Buat set kata yang dikoreksi
    correction_map = {}
    for c in corrections:
        correction_map[c.original_word] = c.corrected_word

    # Proses per paragraf
    paragraphs = original_text.split('\n')
    for para_text in paragraphs:
        if not para_text.strip():
            continue

        p = doc.add_paragraph()
        words = para_text.split()

        for word in words:
            # Cek apakah kata ini perlu dikoreksi
            clean_word = word.strip('.,;:!?()[]{}"""\'\'')
            if clean_word in correction_map:
                # Kata asli (merah, strikethrough)
                run_old = p.add_run(word + " ")
                run_old.font.color.rgb = RGBColor(255, 0, 0)
                run_old.font.strike = True

                # Kata koreksi (hijau)
                corrected = word.replace(clean_word, correction_map[clean_word])
                run_new = p.add_run("[" + corrected + "] ")
                run_new.font.color.rgb = RGBColor(0, 150, 0)
                run_new.bold = True
            else:
                run = p.add_run(word + " ")

    # Legend
    doc.add_paragraph("")
    legend = doc.add_paragraph()
    legend.add_run("Keterangan: ").bold = True
    run_red = legend.add_run("Merah = Kata asli (salah) ")
    run_red.font.color.rgb = RGBColor(255, 0, 0)
    run_green = legend.add_run("Hijau = Kata koreksi (benar)")
    run_green.font.color.rgb = RGBColor(0, 150, 0)

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


def generate_summary(corrections: list, errors: list) -> str:
    """
    Menghasilkan ringkasan revisi dalam format markdown.

    Args:
        corrections: Daftar CorrectionItem.
        errors: Daftar ErrorItem.

    Returns:
        str: Ringkasan dalam format markdown.
    """
    total_errors = len(errors)
    total_corrections = len(corrections)

    # Hitung per tipe error
    error_types = {}
    for e in errors:
        error_types[e.error_type] = error_types.get(e.error_type, 0) + 1

    # Hitung per metode koreksi
    methods = {}
    for c in corrections:
        methods[c.correction_method] = methods.get(c.correction_method, 0) + 1

    from config import ERROR_TYPES, CORRECTION_METHODS

    summary = "# 📊 Ringkasan Revisi\n\n"
    summary += f"- **Total Error Terdeteksi**: {total_errors}\n"
    summary += f"- **Total Koreksi Diterapkan**: {total_corrections}\n"
    summary += f"- **Coverage**: {total_corrections/total_errors*100:.1f}%\n\n" if total_errors > 0 else "\n"

    summary += "## Error per Tipe\n\n"
    summary += "| Tipe Error | Jumlah |\n|---|---|\n"
    for etype, count in error_types.items():
        summary += f"| {ERROR_TYPES.get(etype, etype)} | {count} |\n"

    summary += "\n## Koreksi per Metode\n\n"
    summary += "| Metode | Jumlah |\n|---|---|\n"
    for method, count in methods.items():
        summary += f"| {CORRECTION_METHODS.get(method, method)} | {count} |\n"

    if corrections:
        summary += "\n## Detail Koreksi\n\n"
        summary += "| No | Kata Asli | Koreksi | Metode |\n|---|---|---|---|\n"
        for i, c in enumerate(corrections, 1):
            summary += f"| {i} | {c.original_word} | {c.corrected_word} | {CORRECTION_METHODS.get(c.correction_method, c.correction_method)} |\n"

    return summary
