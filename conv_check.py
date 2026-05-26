from pathlib import Path
from collections import Counter

label_dir = Path("dataset/train/labels")

counts = Counter()

for file in label_dir.glob("*.txt"):
    for line in file.read_text().splitlines():
        if line.strip():
            counts[line.split()[0]] += 1

print(counts)




#----------------------------------------------------


empty = 0

for f in Path("dataset/train/labels").glob("*.txt"):
    if f.read_text().strip() == "":
        empty += 1

print("Empty files:", empty)