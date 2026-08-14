#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""精细诊断：打印边界对的相似度、关键词、模态、判定"""
import json
from llm_utils import (
    get_embeddings, cosine_sim, check_redundant, check_conflict,
    extract_keywords, modal_signal, STRONG_WORDS,
)

with open("test_constraints.json", encoding="utf-8") as f:
    constraints = json.load(f)
id2c = {c["id"]: c for c in constraints}

pairs = [
    ("d02", "d06"),   # GT 冗余，当前漏检
    ("d02", "p06"),   # GT compatible，当前误报
    ("d02", "p03"),   # GT compatible
    ("d01", "d02"),   # GT compatible（关键边界）
    ("d02", "d11"),   # GT compatible
    ("g01", "g06"),   # GT 冗余，当前命中（验证）
    ("g06", "g09"),   # GT compatible，当前不误报（验证）
    ("d08", "p11"),   # GT 冲突，当前漏检
    ("d13", "p11"),   # GT 冲突，当前漏检
    ("p02", "p11"),   # GT compatible，当前误报
    ("d12", "p07"),   # GT compatible（"信息"移出停用词后的风险对）
    ("d08", "d12"),   # GT 冲突，命中（验证）
]

embs = get_embeddings([id2c[a]["content"] for a, _ in pairs] +
                      [id2c[b]["content"] for _, b in pairs])
emb_map = {}
for i, (a, _) in enumerate(pairs):
    emb_map[a] = embs[i]
for i, (_, b) in enumerate(pairs):
    emb_map[b] = embs[len(pairs) + i]

print(f"{'对':<10}{'sim':<8}{'模态1/2':<12}{'冗余':<6}{'冲突':<6} 关键词1 vs 关键词2")
for a, b in pairs:
    t1, t2 = id2c[a]["content"], id2c[b]["content"]
    s = cosine_sim(emb_map[a], emb_map[b])
    r = check_redundant(t1, t2)
    c = check_conflict(t1, t2)
    m1, m2 = modal_signal(t1), modal_signal(t2)
    k1, k2 = extract_keywords(t1), extract_keywords(t2)
    strong = k1 & k2 & STRONG_WORDS
    print(f"{a}-{b:<8}{s:<8.4f}{str(m1)+'/'+str(m2):<12}{str(r):<6}{str(c):<6}")
    print(f"          kw1={sorted(k1)}")
    print(f"          kw2={sorted(k2)}  strong={sorted(strong)}")
