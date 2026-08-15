#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试集错误诊断：打印 GT 对 vs 检出对的差异（FN/FP 明细）"""

import json

from experiment import (
    DEDUP_SIM_THRESHOLD, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH,
    dedup, detect_conflicts,
)

with open("test_set_constraints.json", encoding="utf-8") as f:
    constraints = json.load(f)
with open("test_set_ground_truth.json", encoding="utf-8") as f:
    gt = json.load(f)

id2text = {c["id"]: c["content"] for c in constraints}
gt_red = {frozenset({p["a"], p["b"]}) for p in gt["redundant_pairs"]}
gt_conf = {frozenset({p["a"], p["b"]}) for p in gt["conflict_pairs"]}

# ---- 冗余（D 组，与 F 相同）----
_, merged = dedup(constraints, DEDUP_SIM_THRESHOLD)
pred_red = {frozenset({a, b}) for a, b in merged}
print("=" * 60)
print("冗余检测诊断")
print("=" * 60)
for p in gt["redundant_pairs"]:
    fs = frozenset({p["a"], p["b"]})
    mark = "OK " if fs in pred_red else "FN!"
    print(f"[{mark}] GT: {p['a']} vs {p['b']}  ({p['reason']})")
for fs in pred_red - gt_red:
    a, b = tuple(fs)
    print(f"[FP!] 检出但 GT 未标: {a} vs {b}")

# ---- 冲突（C 组，在原始 20 条上）----
conf_pairs = detect_conflicts(constraints, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH)
pred_conf = {frozenset({a, b}) for a, b in conf_pairs}
print()
print("=" * 60)
print("冲突检测诊断")
print("=" * 60)
for p in gt["conflict_pairs"]:
    fs = frozenset({p["a"], p["b"]})
    mark = "OK " if fs in pred_conf else "FN!"
    print(f"[{mark}] GT: {p['a']} vs {p['b']}  ({p['reason']})")
for fs in pred_conf - gt_conf:
    a, b = tuple(fs)
    print(f"[FP!] 检出但 GT 未标: {a} vs {b}")
    print(f"      {id2text.get(a, a)}")
    print(f"      {id2text.get(b, b)}")
