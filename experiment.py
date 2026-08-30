#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
主实验脚本 v3
=============
约束泛化与冲突消解的最小实验。

组别设计（控制变量法）：
  B : Baseline        - 原始 36 条约束，不做任何处理
  D : Dedup-only      - 仅层次聚类去冗余（消融：关掉冲突组件）
  C : Conflict-only   - 仅冲突检测+消解（消融：关掉去冗余组件）
  F : Full pipeline   - 去冗余 -> 冲突检测 -> 消解（完整方法）
  R : Random Drop     - 随机保留与 F 相同数量约束，重复 N 次取平均（baseline）

关键改进：
  1. 分簇：AgglomerativeClustering 层次聚类（替代贪心相似度聚类）
  2. 冲突检测：相似度初筛 + LLM 精判（无 API 时回退 bge+模态词+话题重叠）
  3. 去冗余：聚类候选 + LLM 验证（无 API 时回退 bge 相似度+关键词重叠）
  4. Random Drop baseline：多次随机采样取平均，与 F 组对比信息覆盖率
  5. 完整评估：Redundancy P/R/F1 与 Conflict P/R/F1

输出：
  experiment_result.json : 全部指标
  final_constraints.txt  : F 组最终约束文本
"""

import json
import random
import re
from collections import defaultdict

import numpy as np
import tiktoken
from sklearn.cluster import AgglomerativeClustering

from llm_utils import (
    get_embeddings,
    cosine_sim,
    check_redundant,
    check_conflict,
    merge_texts,
    merge_conflict_pair,
    HAS_API,
)

# ============================================================
# 配置
# ============================================================
DEDUP_SIM_THRESHOLD = 0.60   # 层次聚类阈值（距离阈值 = 1 - 该值）。聚类只生成候选簇，精判交给 check_redundant，故取宽松值提升召回
CONFLICT_SIM_LOW = 0.35      # 冲突初筛相似度下界
CONFLICT_SIM_HIGH = 0.90     # 冲突初筛相似度上界
N_RANDOM_RUNS = 100          # Random Drop 采样次数
RANDOM_SEED = 42

LEVEL_PRIORITY = {"global": 3, "domain": 2, "page": 1}

# 页面类型核心词提取："电影页面"->电影、"API接口类型页面"->API接口（非贪婪匹配首个"页面"前最短片段）
PAGE_TYPE_RE = re.compile(r"([\u4e00-\u9fffA-Za-z0-9]+?)(?:类型)?页面")

enc = tiktoken.get_encoding("cl100k_base")


# ============================================================
# 工具函数
# ============================================================

def load_data():
    """加载约束与 Ground Truth"""
    with open("test_constraints.json", encoding="utf-8") as f:
        constraints = json.load(f)
    with open("ground_truth.json", encoding="utf-8") as f:
        gt = json.load(f)
    return constraints, gt


def token_count(constraints):
    """统计一组约束的 token 数"""
    text = "\n".join(f"- {c['content']}" for c in constraints)
    return len(enc.encode(text))


def pair_key(a, b):
    """无序对 -> 规范化 key"""
    return frozenset({a, b})


def similarity_matrix(embs):
    """由嵌入向量计算余弦相似度矩阵"""
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    return np.inner(embs, embs) / (norms * norms.T)


def evaluate_pairs(predicted, gt_pairs):
    """
    计算 P/R/F1。
    predicted: [(id_a, id_b), ...]  系统判定的对
    gt_pairs:  [{"a":..,"b":..}, ...]  Ground Truth 对
    """
    gt = {pair_key(p["a"], p["b"]) for p in gt_pairs}
    pred = {pair_key(a, b) for a, b in predicted}
    tp = len(gt & pred)
    fp = len(pred - gt)
    fn = len(gt - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)}


# ============================================================
# 1. 去冗余：层次聚类 + LLM/启发式验证
# ============================================================

def dedup(constraints, sim_threshold):
    """
    层次聚类去冗余。
    1) bge 嵌入 -> 余弦距离矩阵 -> AgglomerativeClustering 得到候选簇
    2) 簇内两两用 check_redundant（LLM 优先，bge+关键词回退）验证
    3) 确认冗余的边用并查集合并，每组取最长/LLM 合并结果作代表

    返回 (kept, merged_pairs)
      kept:         剩余约束列表
      merged_pairs: 系统判定冗余并实际执行合并的边 [(id_a, id_b), ...]
    """
    texts = [c["content"] for c in constraints]
    embs = get_embeddings(texts)
    sim = similarity_matrix(embs)
    dist = np.clip(1.0 - sim, 0.0, 2.0)

    # --- 层次聚类：候选簇 ---
    try:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0 - sim_threshold,
            linkage="average",
            metric="precomputed",
        )
    except TypeError:  # 旧版 sklearn 用 affinity
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0 - sim_threshold,
            linkage="average",
            affinity="precomputed",
        )
    labels = clustering.fit_predict(dist)

    clusters = defaultdict(list)
    for i, lab in enumerate(labels):
        clusters[int(lab)].append(i)

    # --- 并查集 ---
    parent = list(range(len(constraints)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # --- 簇内两两验证冗余 ---
    merged_pairs = []
    for lab, idxs in clusters.items():
        if len(idxs) < 2:
            continue
        for m in range(len(idxs)):
            for n in range(m + 1, len(idxs)):
                i, j = idxs[m], idxs[n]
                if check_redundant(texts[i], texts[j]):
                    union(i, j)
                    merged_pairs.append((constraints[i]["id"], constraints[j]["id"]))

    # --- 按合并组生成剩余约束 ---
    groups = defaultdict(list)
    for i in range(len(constraints)):
        groups[find(i)].append(i)

    kept = []
    for root, idxs in groups.items():
        if len(idxs) == 1:
            kept.append(constraints[idxs[0]])
        else:
            members = [constraints[i] for i in idxs]
            merged_text = merge_texts([m["content"] for m in members])
            # 代表保留最高优先级层级，id 取该层级中内容最长的一条
            # 2026-08-30 代码审计：原 min(...) 在 LEVEL_PRIORITY 数值越大越优先
            # 的定义下会选到最低层（page），应改为 max。最小例子验证：global+page
            # 同簇时 min->page（错），max->global（正确）。真实 43 条测试集上
            # 跨层合并组为 0（LLM 精判普遍对跨层约束判非冗余），本 fix 不影响
            # 当前已落盘的 experiment_result.json，但作为 latent 风险已修复。
            top_level = max(members, key=lambda m: LEVEL_PRIORITY[m["level"]])["level"]
            rep = max((m for m in members if m["level"] == top_level),
                      key=lambda m: len(m["content"]))
            kept.append({"id": rep["id"], "level": rep["level"], "content": merged_text})

    return kept, merged_pairs


# ============================================================
# 2. 冲突检测 + 消解
# ============================================================

def page_type_core(text):
    """
    提取规则文本中的页面类型核心词（如"电影页面"->电影、"API接口类型页面"->API接口）。
    用于例外豁免判定：豁免成立要求两条规则针对同一页面类型。
    """
    m = PAGE_TYPE_RE.search(text)
    return m.group(1) if m else None


def is_exception_waiver(c1, c2):
    """
    例外子句豁免：同层级规则中，"必须X" 与 "子类型Z下可以省略X（例外）" 是
    规则自洽的细化（exception），不是冲突。例："电影必须列出导演" vs
    "电影导演信息可以省略，如果该电影为纪录片"。
    判定：同 level + 一方含"如果…为/是…"（例外句，区别于"如果无法确认"这类
    条件放宽句）+ 同页面类型 + 话题重叠 ≥ 2。
    收紧点（held-out 测试暴露）：页面类型必须相同——"API接口页面必须含参数说明"
    vs "API文档页面可省略参数说明（内部使用）" 页面类型不同（接口 vs 文档），
    是真冲突而非例外豁免。
    """
    if c1["level"] != c2["level"]:
        return False
    texts = [c1["content"], c2["content"]]
    # 例外句特征："如果" + "为/是"（如"如果该电影为纪录片"）
    has_exception = any("如果" in t and ("为" in t or "是" in t) for t in texts)
    if not has_exception:
        return False
    # 同页面类型：例外豁免只适用于同一页面类型下的细化
    t1, t2 = page_type_core(texts[0]), page_type_core(texts[1])
    if not (t1 and t2 and (t1 == t2 or t1 in t2 or t2 in t1)):
        return False
    from llm_utils import extract_keywords
    kw1 = extract_keywords(texts[0])
    kw2 = extract_keywords(texts[1])
    return len(kw1 & kw2) >= 2


def detect_conflicts(constraints, sim_low, sim_high):
    """
    冲突检测：相似度初筛 + LLM/启发式精判 + 例外子句豁免。
    返回预测冲突对 [(id_a, id_b), ...]
    """
    texts = [c["content"] for c in constraints]
    embs = get_embeddings(texts)
    pairs = []
    for i in range(len(constraints)):
        for j in range(i + 1, len(constraints)):
            s = cosine_sim(embs[i], embs[j])
            if sim_low <= s <= sim_high:
                if check_conflict(texts[i], texts[j]):
                    if is_exception_waiver(constraints[i], constraints[j]):
                        continue
                    pairs.append((constraints[i]["id"], constraints[j]["id"]))
    return pairs


def resolve_conflicts(constraints, conflict_pairs):
    """
    冲突消解 v1（删除策略）：按优先级 global > domain > page 删除低优先级约束。
    同优先级不自动消解，标记为 unresolved。
    返回 (final_constraints, removed_count, unresolved_pairs)
    """
    id2idx = {c["id"]: i for i, c in enumerate(constraints)}
    removed = set()
    unresolved = []
    for a, b in conflict_pairs:
        ia, ib = id2idx.get(a), id2idx.get(b)
        if ia is None or ib is None:
            continue
        pa = LEVEL_PRIORITY[constraints[ia]["level"]]
        pb = LEVEL_PRIORITY[constraints[ib]["level"]]
        if pa > pb:
            removed.add(b)
        elif pb > pa:
            removed.add(a)
        else:
            unresolved.append((a, b))
    final = [c for c in constraints if c["id"] not in removed]
    return final, len(removed), unresolved


def resolve_conflicts_merge(constraints, conflict_pairs):
    """
    冲突消解 v2（合并策略）：把每对冲突约束合并为一条，而非删除低优先级——
    高优先级约束保留 id 与 level，content 为两方合并结果
    （强制要求主体 + 低优先级条件改写的例外子句），信息无损。
    同优先级冲突对同样合并（保留第一条的 id）。
    返回 (final_constraints, merged_count, unresolved_pairs, merge_edges)
    merge_edges: [(保留id, 被并入id), ...]，供覆盖率计算把被并入方计为已覆盖。
    """
    items = {c["id"]: dict(c) for c in constraints}
    order = [c["id"] for c in constraints]
    edges = []
    n_merged = 0
    for a, b in conflict_pairs:
        if a not in items or b not in items:
            continue  # 任一方已在先前合并中消失，信息已保留在合并结果里
        ca, cb = items[a], items[b]
        pa, pb = LEVEL_PRIORITY[ca["level"]], LEVEL_PRIORITY[cb["level"]]
        if pa >= pb:
            keep, away = ca, cb
        else:
            keep, away = cb, ca
        items[keep["id"]]["content"] = merge_conflict_pair(
            keep["content"], away["content"], keep["level"], away["level"])
        del items[away["id"]]
        order.remove(away["id"])
        edges.append((keep["id"], away["id"]))
        n_merged += 1
    final = [items[i] for i in order]
    return final, n_merged, [], edges


# ============================================================
# 3. Random Drop Baseline
# ============================================================

def random_drop(constraints, target_count, key_ids, n_runs, seed):
    """
    随机保留 target_count 条约束，重复 n_runs 次取平均。
    指标：
      - token_reduction : token 缩减率（与 F 组可比）
      - coverage        : 关键约束覆盖率（GT 冗余/冲突对涉及的约束被保留的比例）
    返回 (avg_token_reduction, avg_coverage, std_token_reduction)
    """
    rng = np.random.default_rng(seed)
    tokens_full = token_count(constraints)
    reductions, coverages = [], []
    for _ in range(n_runs):
        idxs = rng.choice(len(constraints), target_count, replace=False)
        kept = [constraints[i] for i in idxs]
        reductions.append(1.0 - token_count(kept) / tokens_full)
        kept_ids = {constraints[i]["id"] for i in idxs}
        coverages.append(len(kept_ids & key_ids) / len(key_ids))
    return {
        "token_reduction_mean": round(float(np.mean(reductions)), 4),
        "token_reduction_std": round(float(np.std(reductions)), 4),
        "coverage_mean": round(float(np.mean(coverages)), 4),
        "coverage_std": round(float(np.std(coverages)), 4),
        "n_runs": n_runs,
    }


def coverage_of(kept_ids_or_constraints, key_ids, merged_pairs=None):
    """
    F 组的覆盖率：关键约束要么被保留，要么被合并到保留代表（信息仍在）。
    merged_pairs 提供合并边，用于把被合并的 id 也算作已覆盖。
    """
    if merged_pairs is None:
        kept_ids = {c["id"] for c in kept_ids_or_constraints}
        return len(kept_ids & key_ids) / len(key_ids)
    kept_ids = {c["id"] for c in kept_ids_or_constraints}
    covered = set(kept_ids)
    for a, b in merged_pairs:
        if a in kept_ids:
            covered.add(b)
        if b in kept_ids:
            covered.add(a)
    return len(covered & key_ids) / len(key_ids)


# ============================================================
# 4. 主流程
# ============================================================

def main():
    constraints, gt = load_data()
    n_total = len(constraints)
    print(f"数据集: {n_total} 条约束 | GT: 冗余 {len(gt['redundant_pairs'])} 对, "
          f"冲突 {len(gt['conflict_pairs'])} 对")
    print(f"[LLM] {'使用 API' if HAS_API else '未配置 API，使用 bge+启发式回退'}")

    # 关键约束 = 参与 GT 冗余/冲突标注的约束
    key_ids = set()
    for p in gt["redundant_pairs"] + gt["conflict_pairs"]:
        key_ids.add(p["a"])
        key_ids.add(p["b"])

    tokens_b = token_count(constraints)
    result = {
        "n_constraints_original": n_total,
        "tokens_original": tokens_b,
        "llm_used": HAS_API,
    }

    # ---------- B: Baseline ----------
    b_tokens = tokens_b
    print(f"\n[B] Baseline: {n_total} 条, {b_tokens} tokens")

    # ---------- D: Dedup-only ----------
    d_kept, d_pairs = dedup(constraints, DEDUP_SIM_THRESHOLD)
    d_tokens = token_count(d_kept)
    d_red_eval = evaluate_pairs(d_pairs, gt["redundant_pairs"])
    print(f"[D] Dedup-only: {len(d_kept)} 条, {d_tokens} tokens "
          f"(缩减 {(1 - d_tokens / b_tokens) * 100:.2f}%)")
    print(f"    Redundancy P/R/F1: {d_red_eval}")
    result["D"] = {
        "n_constraints": len(d_kept),
        "tokens": d_tokens,
        "token_reduction": round(1 - d_tokens / b_tokens, 4),
        "redundancy": d_red_eval,
    }

    # ---------- C: Conflict-only ----------
    # 消解策略默认 v1（删除低优先级）；v2（合并，见 resolve_conflicts_merge）的
    # 探索结果存档于 experiment_result_merge_v2.json，上游收益为覆盖率 85%->100%、
    # 代价是 token 缩减 23.09%->11.41%，下游无改善（详见 README）。
    c_pairs = detect_conflicts(constraints, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH)
    c_final, c_removed, c_unresolved = resolve_conflicts(constraints, c_pairs)
    c_tokens = token_count(c_final)
    c_conf_eval = evaluate_pairs(c_pairs, gt["conflict_pairs"])
    print(f"[C] Conflict-only: {len(c_final)} 条, {c_tokens} tokens "
          f"(缩减 {(1 - c_tokens / b_tokens) * 100:.2f}%), 检出 {len(c_pairs)} 对冲突")
    print(f"    Conflict P/R/F1: {c_conf_eval}")
    result["C"] = {
        "n_constraints": len(c_final),
        "tokens": c_tokens,
        "token_reduction": round(1 - c_tokens / b_tokens, 4),
        "conflict_detected": len(c_pairs),
        "conflict_resolved": c_removed,
        "conflict_unresolved": len(c_unresolved),
        "resolution": "delete",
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
          f"(缩减 {(1 - f_tokens / b_tokens) * 100:.2f}%)")
    print(f"    Redundancy P/R/F1: {f_red_eval}")
    print(f"    Conflict P/R/F1:   {f_conf_eval} (检出 {len(f_conf_pairs)} 对)")
    print(f"    关键约束覆盖率: {f_coverage * 100:.2f}%")
    result["F"] = {
        "n_constraints": len(f_final),
        "tokens": f_tokens,
        "token_reduction": round(1 - f_tokens / b_tokens, 4),
        "constraint_reduction": round(1 - len(f_final) / n_total, 4),
        "redundancy": f_red_eval,
        "conflict_detected": len(f_conf_pairs),
        "conflict_resolved": f_removed,
        "conflict_unresolved": len(f_unresolved),
        "resolution": "delete",
        "conflict": f_conf_eval,
        "key_coverage": round(f_coverage, 4),
    }

    # ---------- R: Random Drop ----------
    r_result = random_drop(constraints, len(f_final), key_ids, N_RANDOM_RUNS, RANDOM_SEED)
    print(f"[R] Random Drop x{N_RANDOM_RUNS}: token缩减 {r_result['token_reduction_mean']*100:.2f}% "
          f"± {r_result['token_reduction_std']*100:.2f}% | 覆盖率 {r_result['coverage_mean']*100:.2f}%")
    result["R"] = r_result

    # ---------- 汇总对比 ----------
    print("\n" + "=" * 70)
    print("汇总表")
    print("=" * 70)
    print(f"{'组别':<8}{'约束数':<8}{'Token':<8}{'Token缩减':<12}{'冗余F1':<10}{'冲突F1':<10}")
    for name, label in [("B", "B(原始)"), ("D", "D(去冗余)"), ("C", "C(消冲突)"),
                        ("F", "F(完整)"), ("R", "R(随机)")]:
        if name == "B":
            print(f"{label:<10}{n_total:<10}{b_tokens:<10}{'0%':<14}{'-':<12}{'-':<12}")
        elif name == "R":
            print(f"{label:<10}{len(f_final):<10}{'-':<10}"
                  f"{r_result['token_reduction_mean']*100:.2f}%±{r_result['token_reduction_std']*100:.2f}%"
                  f"{'-':<12}{'-':<12}")
        else:
            r_ = result[name]
            print(f"{label:<10}{r_['n_constraints']:<10}{r_['tokens']:<10}"
                  f"{r_['token_reduction']*100:.2f}%{'':<8}"
                  f"{r_.get('redundancy', {}).get('f1', '-'):<12}"
                  f"{r_.get('conflict', {}).get('f1', '-'):<12}")

    # ---------- 保存 ----------
    with open("experiment_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    final_text = "\n".join(f"- {c['content']}" for c in f_final)
    with open("final_constraints.txt", "w", encoding="utf-8") as f:
        f.write(final_text)

    print("\n结果已保存到 experiment_result.json")
    print(f"最终约束已保存到 final_constraints.txt ({len(f_final)} 条)")


if __name__ == "__main__":
    main()
