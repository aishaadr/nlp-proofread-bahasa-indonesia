"""Analyze wn-ind-def.tab to see how many unique words it contains."""
import re

with open(r"data\wn-ind-def.tab", "r", encoding="utf-8") as f:
    lines = f.readlines()

all_words = set()
for line in lines:
    parts = line.strip().split("\t")
    if len(parts) >= 3:
        definition = parts[2]
        words = definition.split()
        for w in words:
            clean = re.sub(r"[^a-zA-Z]", "", w).lower()
            if len(clean) >= 3 and clean.isalpha():
                all_words.add(clean)

print(f"Total baris: {len(lines)}")
print(f"Total kata unik (>=3 huruf): {len(all_words)}")

# Check overlap with KBBI
from utils.kbbi_loader import get_word_set
kbbi_words = get_word_set()
new_words = all_words - kbbi_words
overlap = all_words & kbbi_words

print(f"\nKBBI word set size: {len(kbbi_words)}")
print(f"Overlap (sudah ada di KBBI): {len(overlap)}")
print(f"Kata BARU (belum ada di KBBI): {len(new_words)}")
print(f"\nContoh 30 kata baru: {sorted(list(new_words))[:30]}")
