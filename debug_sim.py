"""调试脚本：查看 TF-IDF 相似度分布，找到合适的阈值"""
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open("test_constraints.json", "r", encoding="utf-8") as f:
    constraints = json.load(f)

with open("ground_truth.json", "r", encoding="utf-8") as f:
    gt = json.load(f)

texts = [c["content"] for c in constraints]
ids = [c["id"] for c in constraints]

# TF-IDF char n-gram
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=5000)
vec = vectorizer.fit_transform(texts)
sim = cosine_similarity(vec)

print("=== TF-IDF 相似度分布 ===")
print(f"最大值: {sim.max():.4f}")
print(f"均值(不含对角): {sim[~np.eye(len(texts), dtype=bool)].mean():.4f}")
print(f"中位数(不含对角): {np.median(sim[~np.eye(len(texts), dtype=bool)]):.4f}")
print()

# 查看 ground truth 冗余对的相似度
print("=== Ground Truth 冗余对的相似度 ===")
for a, b in gt["redundant_pairs"]:
    ia = ids.index(a)
    ib = ids.index(b)
    print(f"  {a}-{b}: sim={sim[ia][ib]:.4f}  | {texts[ia][:30]}... <-> {texts[ib][:30]}...")

print()
print("=== Ground Truth 冲突对的相似度 ===")
for a, b in gt["conflict_pairs"]:
    ia = ids.index(a)
    ib = ids.index(b)
    print(f"  {a}-{b}: sim={sim[ia][ib]:.4f}  | {texts[ia][:30]}... <-> {texts[ib][:30]}...")

print()
# 找出相似度最高的非自身对
print("=== 相似度 Top-15 对 ===")
pairs = []
for i in range(len(texts)):
    for j in range(i+1, len(texts)):
        pairs.append((sim[i][j], ids[i], ids[j], texts[i][:25], texts[j][:25]))
pairs.sort(reverse=True)
for s, a, b, t1, t2 in pairs[:15]:
    is_red = (a, b) in [(x[0], x[1]) for x in gt["redundant_pairs"]] or (b, a) in [(x[0], x[1]) for x in gt["redundant_pairs"]]
    is_conf = (a, b) in [(x[0], x[1]) for x in gt["conflict_pairs"]] or (b, a) in [(x[0], x[1]) for x in gt["conflict_pairs"]]
    tag = "冗余" if is_red else ("冲突" if is_conf else "")
    print(f"  sim={s:.4f} {a}-{b} {tag:4s} | {t1}... <-> {t2}...")
