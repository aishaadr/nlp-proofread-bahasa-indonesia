"""Quick end-to-end pipeline test."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.text_extraction import extract_text, get_statistics
from utils.preprocessing import preprocess_text
from utils.error_detection import detect_errors
from utils.correction import correct_errors
from utils.context_validation import validate_context
from utils.evaluation import evaluate_corrections

# 1. Read sample file
with open("data/sample_test.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("=" * 60)
print("1. TEXT EXTRACTION")
print("=" * 60)
stats = get_statistics(raw_text)
print(f"   Paragraf: {stats['jumlah_paragraf']}")
print(f"   Kata: {stats['jumlah_kata']}")
print(f"   Karakter: {stats['jumlah_karakter']}")

# 2. Preprocessing
print("\n" + "=" * 60)
print("2. PREPROCESSING")
print("=" * 60)
preprocessed = preprocess_text(raw_text)
print(f"   Kalimat: {len(preprocessed['sentences'])}")
print(f"   Total token: {len(preprocessed['all_tokens'])}")

# 3. Error Detection
print("\n" + "=" * 60)
print("3. ERROR DETECTION")
print("=" * 60)
errors = detect_errors(preprocessed["sentences"], preprocessed["tokens"])
print(f"   Total error: {len(errors)}")
for e in errors:
    print(f"   - [{e.error_type}] '{e.word}' -> saran: '{e.suggestion}' (conf: {e.confidence:.0%})")

# 4. Correction
print("\n" + "=" * 60)
print("4. CORRECTION")
print("=" * 60)
corrections = correct_errors(errors, preprocessed["sentences"], preprocessed["tokens"])
print(f"   Total koreksi: {len(corrections)}")
for c in corrections:
    print(f"   - '{c.original_word}' -> '{c.corrected_word}' [{c.correction_method}] (conf: {c.confidence:.0%})")

# 5. Context Validation
print("\n" + "=" * 60)
print("5. CONTEXT VALIDATION")
print("=" * 60)
validated = validate_context(corrections, preprocessed["sentences"])
print(f"   Validated corrections: {len(validated)}")

# 6. Evaluation
print("\n" + "=" * 60)
print("6. EVALUATION")
print("=" * 60)
eval_results = evaluate_corrections(errors, validated)
print(f"   Total errors: {eval_results['total_errors_detected']}")
print(f"   Total corrections: {eval_results['total_corrections_applied']}")
print(f"   Coverage: {eval_results['correction_coverage']:.1%}")
print(f"   Avg confidence: {eval_results['average_confidence']:.1%}")
print(f"   Acceptable: {eval_results['is_acceptable']}")
print(f"   Methods used: {eval_results['methods_used']}")

print("\n" + "=" * 60)
print("PIPELINE TEST COMPLETE!")
print("=" * 60)
