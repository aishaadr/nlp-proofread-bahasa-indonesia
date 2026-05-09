"""Debug remaining wrong cases after fix."""
from utils.correction import _levenshtein_distance, _count_common_chars

# berikt -> berikat (wrong) vs berikut (correct)
# serng -> sereng (wrong) vs sering (correct)  
# hinga -> hingar (wrong) vs hingga (correct)

cases = [
    ("berikt", "berikat", "berikut"),
    ("serng", "sereng", "sering"),
    ("hinga", "hingar", "hingga"),
]

for typo, wrong, correct in cases:
    print(f"\n=== '{typo}' ===")
    print(f"  wrong='{wrong}': dist={_levenshtein_distance(typo, wrong)}, "
          f"len_diff_to_+1={abs(len(wrong) - (len(typo) + 1))}, "
          f"common_chars={_count_common_chars(typo, wrong)}")
    print(f"  correct='{correct}': dist={_levenshtein_distance(typo, correct)}, "
          f"len_diff_to_+1={abs(len(correct) - (len(typo) + 1))}, "
          f"common_chars={_count_common_chars(typo, correct)}")
    
    # Check subsequence matching
    def is_subsequence(short, long):
        """Check if short is a subsequence of long (all chars appear in order)."""
        it = iter(long)
        return all(c in it for c in short)
    
    print(f"  '{typo}' is subseq of '{wrong}': {is_subsequence(typo, wrong)}")
    print(f"  '{typo}' is subseq of '{correct}': {is_subsequence(typo, correct)}")
