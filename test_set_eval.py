#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Held-out 测试集评估
====================
方案 A：独立测试集（held-out test set）验证。

与 experiment.py 的唯一区别：数据换成 test_set_constraints.json（20 条新规则，
题材与训练集不重复但同领域）。pipeline、阈值、prompt 全部冻结：
  - DEDUP_SIM_THRESHOLD    = 0.60   （与 experiment.py 完全一致）
  - CONFLICT_SIM_LOW/HIGH  = 0.35 / 0.90
  - check_redundant 内部 sim_threshold = 0.65（llm_utils 默认值，未改）
  - LLM_PROMPT_VERSION     = v6-exempt2（llm_utils 中固定，未改）

不重新调参、不迭代 prompt；GT 为人工三分类标注（5 冗余 / 4 冲突 / 其余兼容）。

输出：
  test_set_result.json : 测试集指标
  test_set_final_constraints.txt : F 组最终约束
"""

import json

from experiment import (
    DEDUP_SIM_THRESHOLD,
    CONFLICT_SIM_LOW,
    CONFLICT_SIM_HIGH,
    dedup,
    detect_conflicts,
    resolve_conflicts,
    evaluate_pairs,
    token_count,
    coverage_of,
    load_data,
)
from llm_utils import HAS_API

DATA_FILE = "test_set_constraints.json"
GT_FILE = "test_set_ground_truth.json"


def main():
    # 1. 加载测试集（替换 load_data 默认文件）
    with open(DATA_FILE, encoding="utf-8") as f:
        constraints = json.load(f)
    with open(GT_FILE, encoding="utf-8") as f:
        gt = json.load(f)

    n_total = len(constraints)
    print(f"[Test Set] {n_total} 条约束 | GT: 冗余 {len(gt['redundant_pairs'])} 对, "
          f"冲突 {len(gt['conflict_pairs'])} 对")
    print(f"[Test Set] pipeline 已冻结（与训练集实验参数一致）| LLM: "
          f"{'使用 API' if HAS_API else '未配置 API，bge+启发式回退'}")

    key_ids = set()
    for p in gt["redundant_pairs"] + gt["conflict_pairs"]:
        key_ids.add(p["a"])
        key_ids.add(p["b"])

    tokens_b = token_count(constraints)
    result = {
        "dataset": DATA_FILE,
        "n_constraints_original": n_total,
        "tokens_original": tokens_b,
        "llm_used": HAS_API,
        "frozen_params": {
            "dedup_sim_threshold": DEDUP_SIM_THRESHOLD,
            "conflict_sim_low": CONFLICT_SIM_LOW,
            "conflict_sim_high": CONFLICT_SIM_HIGH,
            "llm_prompt_version": "v6-exempt2 (fixed in llm_utils)",
        },
    }

    # ---------- D: Dedup-only ----------
    d_kept, d_pairs = dedup(constraints, DEDUP_SIM_THRESHOLD)
    d_tokens = token_count(d_kept)
    d_red_eval = evaluate_pairs(d_pairs, gt["redundant_pairs"])
    print(f"[D] Dedup-only: {len(d_kept)} 条, {d_tokens} tokens "
          f"(缩减 {(1 - d_tokens / tokens_b) * 100:.2f}%)")
    print(f"    Redundancy P/R/F1: {d_red_eval}")
    result["D"] = {
        "n_constraints": len(d_kept),
        "tokens": d_tokens,
        "token_reduction": round(1 - d_tokens / tokens_b, 4),
        "redundancy": d_red_eval,
    }

    # ---------- C: Conflict-only ----------
    c_pairs = detect_conflicts(constraints, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH)
    c_final, c_removed, c_unresolved = resolve_conflicts(constraints, c_pairs)
    c_tokens = token_count(c_final)
    c_conf_eval = evaluate_pairs(c_pairs, gt["conflict_pairs"])
    print(f"[C] Conflict-only: {len(c_final)} 条, {c_tokens} tokens "
          f"(缩减 {(1 - c_tokens / tokens_b) * 100:.2f}%), 检出 {len(c_pairs)} 对冲突")
    print(f"    Conflict P/R/F1: {c_conf_eval}")
    result["C"] = {
        "n_constraints": len(c_final),
        "tokens": c_tokens,
        "token_reduction": round(1 - c_tokens / tokens_b, 4),
        "conflict_detected": len(c_pairs),
        "conflict_resolved": c_removed,
        "conflict_unresolved": len(c_unresolved),
        "conflict": c_conf_eval,
    }

    # ---------- F: Full pipeline ----------
    f_kept, f_pairs = dedup(constraints, DEDUP_SIM_THRESHOLD)
    f_conf_pairs = detect_conflicts(f_kept, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH)
    f_final, f_removed, f_unresolved = resolve_conflicts(f_kept, f_conf_pairs)
    f_tokens = token_count(f_final)
    f_red_eval = evaluate_pairs(f_pairs, gt["redundant_pairs"])
    f_conf_eval = evaluate_pairs(f_conf_pairs, gt["conflict_pairs"])
    f_coverage = coverage_of(f_final, key_ids, f_pairs)
    print(f"[F] Full: {len(f_final)} 条, {f_tokens} tokens "
          f"(缩减 {(1 - f_tokens / tokens_b) * 100:.2f}%)")
    print(f"    Redundancy P/R/F1: {f_red_eval}")
    print(f"    Conflict P/R/F1:   {f_conf_eval} (检出 {len(f_conf_pairs)} 对)")
    print(f"    关键约束覆盖率: {f_coverage * 100:.2f}%")
    result["F"] = {
        "n_constraints": len(f_final),
        "tokens": f_tokens,
        "token_reduction": round(1 - f_tokens / tokens_b, 4),
        "constraint_reduction": round(1 - len(f_final) / n_total, 4),
        "redundancy": f_red_eval,
        "conflict_detected": len(f_conf_pairs),
        "conflict_resolved": f_removed,
        "conflict_unresolved": len(f_unresolved),
        "conflict": f_conf_eval,
        "key_coverage": round(f_coverage, 4),
    }

    # ---------- 汇总 ----------
    print("\n" + "=" * 70)
    print("测试集汇总表（B/D/C/F，参数冻结）")
    print("=" * 70)
    print(f"{'组别':<8}{'约束数':<8}{'Token':<8}{'Token缩减':<12}{'冗余F1':<10}{'冲突F1':<10}")
    print(f"{'B(原始)':<10}{n_total:<10}{tokens_b:<10}{'0%':<14}{'-':<12}{'-':<12}")
    for name, label in [("D", "D(去冗余)"), ("C", "C(消冲突)"), ("F", "F(完整)")]:
        r_ = result[name]
        print(f"{label:<10}{r_['n_constraints']:<10}{r_['tokens']:<10}"
              f"{r_['token_reduction'] * 100:.2f}%{'':<8}"
              f"{r_.get('redundancy', {}).get('f1', '-'):<12}"
              f"{r_.get('conflict', {}).get('f1', '-'):<12}")

    with open("test_set_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    final_text = "\n".join(f"- {c['content']}" for c in f_final)
    with open("test_set_final_constraints.txt", "w", encoding="utf-8") as f:
        f.write(final_text)

    print("\n结果已保存到 test_set_result.json")
    print(f"最终约束已保存到 test_set_final_constraints.txt ({len(f_final)} 条)")


if __name__ == "__main__":
    main()
