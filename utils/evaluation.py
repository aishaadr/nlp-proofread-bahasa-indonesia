"""
Modul 8: Evaluation
====================
Evaluasi hasil koreksi:
1. Correction Accuracy
2. Rule Match
3. Output Consistency

Threshold: Accuracy ≥ 80%
"""

from typing import List, Dict
from config import ACCURACY_THRESHOLD


def evaluate_corrections(
    errors: list,
    corrections: list,
    ground_truth: dict = None,
) -> Dict:
    """
    Evaluasi hasil koreksi.

    Args:
        errors: Daftar ErrorItem yang terdeteksi.
        corrections: Daftar CorrectionItem yang diterapkan.
        ground_truth: (Opsional) Dict {kata_asli: kata_benar} untuk validasi.

    Returns:
        dict: Metrik evaluasi.
    """
    total_errors = len(errors)
    total_corrections = len(corrections)

    # ============================================================
    # 1. Correction Coverage (berapa % error yang dikoreksi)
    # ============================================================
    coverage = total_corrections / total_errors if total_errors > 0 else 0.0

    # ============================================================
    # 2. Correction Accuracy (jika ada ground truth)
    # ============================================================
    accuracy = None
    correct_count = 0
    incorrect_count = 0

    if ground_truth:
        for c in corrections:
            if c.original_word in ground_truth:
                if c.corrected_word == ground_truth[c.original_word]:
                    correct_count += 1
                else:
                    incorrect_count += 1
        accuracy = correct_count / total_corrections if total_corrections > 0 else 0.0

    # ============================================================
    # 3. Average Confidence
    # ============================================================
    avg_confidence = 0.0
    if corrections:
        avg_confidence = sum(c.confidence for c in corrections) / len(corrections)

    # ============================================================
    # 4. Rule Match (berapa metode koreksi yang digunakan)
    # ============================================================
    methods_used = set(c.correction_method for c in corrections)

    # ============================================================
    # 5. Acceptable?
    # ============================================================
    is_acceptable = False
    if accuracy is not None:
        is_acceptable = accuracy >= ACCURACY_THRESHOLD
    else:
        # Tanpa ground truth, gunakan confidence sebagai proxy
        is_acceptable = avg_confidence >= ACCURACY_THRESHOLD

    # ============================================================
    # Compile results
    # ============================================================
    results = {
        "total_errors_detected": total_errors,
        "total_corrections_applied": total_corrections,
        "correction_coverage": coverage,
        "correction_accuracy": accuracy,
        "correct_corrections": correct_count,
        "incorrect_corrections": incorrect_count,
        "average_confidence": avg_confidence,
        "methods_used": list(methods_used),
        "accuracy_threshold": ACCURACY_THRESHOLD,
        "is_acceptable": is_acceptable,
    }

    return results


def format_evaluation_report(results: dict) -> str:
    """
    Format hasil evaluasi menjadi laporan markdown.

    Args:
        results: Dict dari evaluate_corrections().

    Returns:
        str: Laporan dalam format markdown.
    """
    report = "# 📈 Laporan Evaluasi\n\n"

    # Status
    status = "✅ ACCEPTABLE" if results["is_acceptable"] else "❌ BELUM ACCEPTABLE"
    report += f"## Status: {status}\n\n"
    report += f"Threshold: Accuracy ≥ {results['accuracy_threshold']:.0%}\n\n"

    # Metrik utama
    report += "## Metrik Utama\n\n"
    report += "| Metrik | Nilai |\n|---|---|\n"
    report += f"| Total Error Terdeteksi | {results['total_errors_detected']} |\n"
    report += f"| Total Koreksi Diterapkan | {results['total_corrections_applied']} |\n"
    report += f"| Correction Coverage | {results['correction_coverage']:.1%} |\n"

    if results["correction_accuracy"] is not None:
        report += f"| Correction Accuracy | {results['correction_accuracy']:.1%} |\n"
        report += f"| Koreksi Benar | {results['correct_corrections']} |\n"
        report += f"| Koreksi Salah | {results['incorrect_corrections']} |\n"
    else:
        report += "| Correction Accuracy | ⚠️ Ground truth belum tersedia |\n"

    report += f"| Rata-rata Confidence | {results['average_confidence']:.1%} |\n"
    report += f"| Metode Digunakan | {', '.join(results['methods_used']) if results['methods_used'] else '-'} |\n"

    return report
