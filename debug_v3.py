#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""调试：分析冗余/冲突检测的漏检与误报"""
import json
from collections import defaultdict
import numpy as np
import tiktoken
from sklearn.cluster import AgglomerativeClustering
from llm_utils import get_embeddings, cosine_sim, check_redundant, check_conflict
from experiment import (
    dedup, detect_conflicts, pair_key, similarity_matrix, LEVEL_PRIORITY,
)

with open("test_constraints.json", encoding="utf-8") as f:
    constraints = json.load(f)
with open("ground_truth.json", encoding="utf-8") as f:
    gt = json.load(f)

id2idx = {c["id"]: i for i, c in enumerate(constraints)}
texts = [c["content"] for c in constraints]
embs = get_embeddings(texts)
sim = similarity_matrix(embs)

print("=" * 70)
print("1. GT 冗余对 vs 检测结果")
print("=" * 70)
_, d_pairs = dedup(constraints, 0.60)
pred_red = {pair_key(a, b) for a, b in d_pairs}
gt_red = {pair_key(p["a"], p["b"]) for p in gt["redundant_pairs"]}

print("\n--- 漏检 (GT有, 系统无) ---")
for p in gt["redundant_pairs"]:
    k = pair_key(p["a"], p["b"])
    if k not in pred_red:
        i, j = id2idx[p["a"]], id2idx[p["b"]]
        print(f"  {p['a']}-{p['b']}: sim={sim[i][j]:.4f} | {texts[i][:30]}... vs {texts[j][:30]}...")

print("\n--- 误报 (系统有, GT无) ---")
for a, b in d_pairs:
    k = pair_key(a, b)
    if k not in gt_red:
        i, j = id2idx[a], id2idx[b]
        print(f"  {a}-{b}: sim={sim[i][j]:.4f} | {texts[i][:30]}... vs {texts[j][:30]}...")

print("\n--- 命中 ---")
for a, b in d_pairs:
    k = pair_key(a, b)
    if k in gt_red:
        print(f"  {a}-{b}")

print("\n" + "=" * 70)
print("2. GT 冗余对的相似度分布")
print("=" * 70)
for p in gt["redundant_pairs"]:
    i, j = id2idx[p["a"]], id2idx[p["b"]]
    print(f"  {p['a']}-{p['b']}: sim={sim[i][j]:.4f}")

print("\n" + "=" * 70)
print("3. GT 冲突对 vs 检测结果")
print("=" * 70)
c_pairs = detect_conflicts(constraints, 0.35, 0.90)
pred_conf = {pair_key(a, b) for a, b in c_pairs}
gt_conf = {pair_key(p["a"], p["b"]) for p in gt["conflict_pairs"]}

print("\n--- 漏检 (GT有, 系统无) ---")
for p in gt["conflict_pairs"]:
    k = pair_key(p["a"], p["b"])
    if k not in pred_conf:
        i, j = id2idx[p["a"]], id2idx[p["b"]]
        print(f"  {p['a']}-{p['b']}: sim={sim[i][j]:.4f} | {texts[i][:30]}... vs {texts[j][:30]}...")

print("\n--- 误报 (系统有, GT无) ---")
for a, b in c_pairs:
    k = pair_key(a, b)
    if k not in gt_conf:
        i, j = id2idx[a], id2idx[b]
        print(f"  {a}-{b}: sim={sim[i][j]:.4f} | {texts[i][:30]}... vs {texts[j][:30]}...")

print("\n--- 命中 ---")
for a, b in c_pairs:
    k = pair_key(a, b)
    if k in gt_conf:
        print(f"  {a}-{b}")

print("\n" + "=" * 70)
print("4. GT 冲突对的相似度分布")
print("=" * 70)
for p in gt["conflict_pairs"]:
    i, j = id2idx[p["a"]], id2idx[p["b"]]
    print(f"  {p['a']}-{p['b']}: sim={sim[i][j]:.4f}")
