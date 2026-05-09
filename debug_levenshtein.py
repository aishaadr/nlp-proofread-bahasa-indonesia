"""Debug why Levenshtein picks wrong corrections."""
from utils.kbbi_loader import get_word_set, load_kbbi_data

load_kbbi_data()
word_set = get_word_set()

# Check if correct words exist in KBBI
test_words = {
    "orag": "orang",
    "mengpa": "mengapa",
    "berikt": "berikut",
    "merupkan": "merupakan",
    "keselruhan": "keseluruhan",
    "tertntu": "tertentu",
    "serng": "sering",
    "hinga": "hingga",
}

print("=" * 60)
print("1. Apakah kata yang BENAR ada di KBBI word set?")
print("=" * 60)
for typo, correct in test_words.items():
    in_set = correct in word_set
    print(f"  '{correct}' in KBBI: {in_set}")

print()
print("=" * 60)
print("2. Apa yang dipilih Levenshtein sekarang?")
print("=" * 60)
from utils.correction import levenshtein_correction, _levenshtein_distance, _get_candidate_words

for typo, correct in test_words.items():
    result = levenshtein_correction(typo)
    picked = result.corrected_word if result else "NONE"
    
    # Also compute distances
    correct_dist = _levenshtein_distance(typo, correct)
    picked_dist = _levenshtein_distance(typo, picked) if result else -1
    
    status = "OK" if picked == correct else "WRONG"
    print(f"  {status} '{typo}' -> picked '{picked}' (dist={picked_dist}), correct '{correct}' (dist={correct_dist})")

print()
print("=" * 60)
print("3. Debug candidate filtering untuk 'orag'")
print("=" * 60)
word = "orag"
candidates = _get_candidate_words(word, word_set)
print(f"  Candidates count: {len(candidates)}")
print(f"  'orang' in candidates: {'orang' in candidates}")

# Check filter conditions for 'orang'
w = "orang"
print(f"  len diff: |{len(w)} - {len(word)}| = {abs(len(w) - len(word))}")
print(f"  first char match: {w[0] == word[0]}")
print(f"  filter: len_diff<=2={abs(len(w)-len(word))<=2}, first_char={w[0]==word[0]}")

# Show top 10 candidates by distance
dists = [(c, _levenshtein_distance(word, c)) for c in candidates]
dists.sort(key=lambda x: x[1])
print(f"  Top 10 candidates:")
for c, d in dists[:10]:
    print(f"    '{c}' dist={d}")

print()
print("=" * 60)
print("4. Debug candidate filtering untuk 'merupkan'")
print("=" * 60)
word = "merupkan"
candidates = _get_candidate_words(word, word_set)
print(f"  Candidates count: {len(candidates)}")
print(f"  'merupakan' in candidates: {'merupakan' in candidates}")
w = "merupakan"
print(f"  len diff: |{len(w)} - {len(word)}| = {abs(len(w) - len(word))}")
print(f"  first char match: {w[0] == word[0]}")

dists = [(c, _levenshtein_distance(word, c)) for c in candidates]
dists.sort(key=lambda x: x[1])
print(f"  Top 10 candidates:")
for c, d in dists[:10]:
    print(f"    '{c}' dist={d}")
