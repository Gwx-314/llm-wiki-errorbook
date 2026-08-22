# -*- coding: utf-8 -*-
"""
下游实验显著性分析：6 组 × 10 任务

背景：第一张下游结果表中 DO(20.00%) 与 OURS(22.22%) 仅差 2 次检查（90 次评估），
组间差异是否显著需要统计检验。本脚本做两件事：

1. 每组错误率的 95% 置信区间（task 级 bootstrap，重采样 10 个任务）
2. 组间配对差异检验（paired bootstrap：同一任务在两组下的失败数配对，
   重采样任务并计算差异分布，p 值 = 差异≤0 的比例的双侧修正）

用法：python wiki_significance.py
输入：wiki_results.json（task_results 部分）
输出：wiki_significance.json + 控制台表格
"""
import json
import random
import math
import os

RESULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_results.json")
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_significance.json")

N_BOOT = 10000
SEED = 42


def load_task_data():
    with open(RESULT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    groups = data["groups"]
    task_ids = sorted(data["task_results"].keys())
    # fails[g][t], evals[g][t]
    fails = {g: [] for g in groups}
    evals = {g: [] for g in groups}
    for t in task_ids:
        for g in groups:
            fails[g].append(data["task_results"][t][g]["n_fail"])
            evals[g].append(data["task_results"][t][g]["n_evaluated"])
    return groups, task_ids, fails, evals


def error_rate(fs, es):
    tf, te = sum(fs), sum(es)
    return tf / te if te else 0.0


def bootstrap_ci(fs, es, rng, n_boot=N_BOOT, alpha=0.05):
    """task 级重采样，返回错误率分布的 2.5%/50%/97.5% 分位"""
    n = len(fs)
    rates = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        f = [fs[i] for i in idx]
        e = [es[i] for i in idx]
        rates.append(error_rate(f, e))
    rates.sort()
    lo = rates[int(alpha / 2 * n_boot)]
    mid = rates[int(0.5 * n_boot)]
    hi = rates[int((1 - alpha / 2) * n_boot)]
    return lo, mid, hi


def paired_bootstrap_p(fa, ea, fb, eb, rng, n_boot=N_BOOT):
    """
    配对 bootstrap：同一任务下 A/B 的失败差异。
    diff = errA - errB（重采样任务后汇总）。
    双侧 p = 2 * min(P(diff<=0), P(diff>=0))，截断到 [0,1]。
    """
    n = len(fa)
    cnt_le = 0
    cnt_ge = 0
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ra = error_rate([fa[i] for i in idx], [ea[i] for i in idx])
        rb = error_rate([fb[i] for i in idx], [eb[i] for i in idx])
        d = ra - rb
        diffs.append(d)
        if d <= 0:
            cnt_le += 1
        if d >= 0:
            cnt_ge += 1
    p_le = cnt_le / n_boot
    p_ge = cnt_ge / n_boot
    p = min(1.0, 2 * min(p_le, p_ge))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return p, lo, hi


def wilson_ci(k, n, z=1.96):
    """二项比例 Wilson 区间（ pooled 视角：把 90 次检查当独立样本的上界参考）"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main():
    rng = random.Random(SEED)
    groups, task_ids, fails, evals = load_task_data()

    # ---------- 1. 各组错误率 + CI ----------
    ci_table = {}
    print("=" * 78)
    print("各组 Wiki 编译错误率（task 级 bootstrap 95%% CI, %d 次）" % N_BOOT)
    print("=" * 78)
    print("%-6s %-8s %-10s %-22s %-22s" % ("Group", "Fails", "ErrRate", "Bootstrap 95% CI", "Wilson 95% CI(独立上界)"))
    for g in groups:
        k, n = sum(fails[g]), sum(evals[g])
        lo, mid, hi = bootstrap_ci(fails[g], evals[g], rng)
        wlo, whi = wilson_ci(k, n)
        ci_table[g] = {
            "fails": k, "evaluated": n, "error_rate": round(k / n, 4),
            "bootstrap_ci95": [round(lo, 4), round(hi, 4)],
            "wilson_ci95_independent": [round(wlo, 4), round(whi, 4)],
        }
        print("%-6s %-8d %-10.2f%% [%.1f%%, %.1f%%]      [%.1f%%, %.1f%%]"
              % (g, k, 100 * k / n, 100 * lo, 100 * hi, 100 * wlo, 100 * whi))

    # ---------- 2. 两两配对检验 ----------
    print()
    print("=" * 78)
    print("组间配对 bootstrap 检验（双侧 p 值，diff = 行组错误率 - 列组错误率）")
    print("=" * 78)
    pair_table = {}
    header = "%-6s" % "" + "".join("%-14s" % g for g in groups)
    print(header)
    for ga in groups:
        row = "%-6s" % ga
        for gb in groups:
            if ga == gb:
                row += "%-14s" % "-"
                continue
            p, dlo, dhi = paired_bootstrap_p(
                fails[ga], evals[ga], fails[gb], evals[gb], rng)
            key = "%s_vs_%s" % (ga, gb)
            pair_table[key] = {
                "diff_error_rate": round(error_rate(fails[ga], evals[ga])
                                         - error_rate(fails[gb], evals[gb]), 4),
                "diff_ci95": [round(dlo, 4), round(dhi, 4)],
                "p_value": round(p, 4),
                "significant_at_0.05": p < 0.05,
            }
            star = "*" if p < 0.05 else " "
            row += "%-14s" % ("p=%.3f%s" % (p, star))
        print(row)

    # ---------- 3. 关键结论 ----------
    print()
    print("=" * 78)
    print("关键结论")
    print("=" * 78)
    conclusions = []

    p_neb_ours = pair_table["NEB_vs_OURS"]["p_value"]
    conclusions.append(
        "NEB vs OURS: p=%.3f %s —— Error Book 整体有效性的下游证据%s"
        % (p_neb_ours, "显著" if p_neb_ours < 0.05 else "不显著",
           "（显著）" if p_neb_ours < 0.05 else "（10 任务样本量下未达显著，需扩任务数）"))

    def _er(g):
        return 100 * error_rate(fails[g], evals[g])

    p_do_ours = pair_table["DO_vs_OURS"]["p_value"]
    p_rd_ours = pair_table["RD_vs_OURS"]["p_value"]
    p_rd_do = pair_table["RD_vs_DO"]["p_value"]
    conclusions.append(
        "DO vs OURS: p=%.3f（%.2f%% vs %.2f%%，%s显著）"
        % (p_do_ours, _er("DO"), _er("OURS"),
           "" if p_do_ours < 0.05 else "不"))
    conclusions.append(
        "RD vs OURS: p=%.3f；RD vs DO: p=%.3f —— 智能删减优于随机删减的下游证据%s"
        % (p_rd_ours, p_rd_do,
           "部分成立" if (p_rd_do < 0.05 or p_rd_ours < 0.05) else "在当前样本量下不显著"))

    p_neb_orig = pair_table["NEB_vs_ORIG"]["p_value"]
    conclusions.append(
        "NEB vs ORIG: p=%.3f —— 原版 Error Book 36 条规则 vs 无规则的差异%s"
        % (p_neb_orig, "显著" if p_neb_orig < 0.05 else "不显著"))

    for c in conclusions:
        print(" - " + c)
    print()
    print("* 表示 p < 0.05。注意：10 个任务为配对单元，检查项之间存在任务内相关性，")
    print("  task 级重采样是最保守口径；Wilson 区间按检查级独立假设给出，仅供参考。")

    # ---------- 4. 落盘 ----------
    out = {
        "description": "下游实验显著性分析：task 级配对 bootstrap（%d 次，seed=%d）" % (N_BOOT, SEED),
        "n_tasks": len(task_ids),
        "group_ci": ci_table,
        "pairwise": pair_table,
        "conclusions": conclusions,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print()
    print("已写入 %s" % OUTPUT_FILE)


if __name__ == "__main__":
    main()
