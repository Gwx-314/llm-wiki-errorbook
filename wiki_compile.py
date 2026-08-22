#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wiki 编译下游实验
=================
评估不同 Error Book 组别对 Wiki 页面编译质量的影响。

实验设计：
  - 每组用各自的 Error Book 指导 LLM 编译 Wiki 页面
  - 所有组编译的页面统一用 Ours（完整流程）输出作为 golden standard 检查
  - Error Rate = 违反 golden 约束数 / golden 检查总数

6 组对比：
  NEB : No Error Book   — 无约束，LLM 自由编译
  ORIG: Original         — 原始 36 条约束
  RD  : Random Drop      — 随机保留与 Ours 相同数量
  DO  : Dedup Only       — 仅去冗余后的约束
  CO  : Conflict Only    — 仅冲突消解后的约束
  OURS: Ours (Full)      — 完整流程后的约束（= golden standard）

输出：
  wiki_results.json       : 完整结果
  wiki_failure_cases.json : 典型失败案例
  wiki_pages/             : 编译的 Wiki 页面（Markdown）
"""

import json
import os
import random

import tiktoken

from experiment import (
    DEDUP_SIM_THRESHOLD,
    CONFLICT_SIM_LOW,
    CONFLICT_SIM_HIGH,
    dedup,
    detect_conflicts,
    resolve_conflicts,
    resolve_conflicts_merge,
    token_count,
)
from llm_utils import HAS_API, call_llm, _load_dotenv, _cached_llm
from wiki_tasks import WIKI_TASKS, get_applicable_constraints
from wiki_checker import check_page

_load_dotenv()

WIKI_PAGES_DIR = "wiki_pages"
RD_SEED = 42
GROUP_ORDER = ["NEB", "ORIG", "RD", "DO", "CO", "OURS"]


# ============================================================
# 1. 生成 6 组 Error Book + Golden Standard
# ============================================================

def generate_error_books():
    """运行 pipeline 生成各组的 Error Book。Ours 组输出同时作为 golden standard。"""
    with open("test_constraints.json", encoding="utf-8") as f:
        original = json.load(f)

    # OURS: Full pipeline（冲突消解 v1=删除策略；v2=合并策略的探索结果
    # 见 wiki_results_merge_v2.json，下游无改善，见 README）
    ours_kept, _ = dedup(original, DEDUP_SIM_THRESHOLD)
    ours_conf_pairs = detect_conflicts(ours_kept, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH)
    ours_final, _, _ = resolve_conflicts(ours_kept, ours_conf_pairs)

    # DO: Dedup Only
    do_kept, _ = dedup(original, DEDUP_SIM_THRESHOLD)

    # CO: Conflict Only
    co_pairs = detect_conflicts(original, CONFLICT_SIM_LOW, CONFLICT_SIM_HIGH)
    co_final, _, _ = resolve_conflicts(original, co_pairs)

    # RD: Random Drop (与 Ours 同数量)
    rng = random.Random(RD_SEED)
    rd_indices = rng.sample(range(len(original)), len(ours_final))
    rd = [original[i] for i in rd_indices]

    books = {
        "NEB": [],
        "ORIG": original,
        "RD": rd,
        "DO": do_kept,
        "CO": co_final,
        "OURS": ours_final,
    }

    print("=" * 70)
    print("Error Book 生成")
    print("=" * 70)
    for name in GROUP_ORDER:
        book = books[name]
        n = len(book)
        tokens = token_count(book) if book else 0
        print(f"  {name:6s}: {n:3d} 条约束, {tokens:5d} tokens")

    return books, ours_final  # ours_final 作为 golden standard


# ============================================================
# 2. Wiki 页面编译
# ============================================================

def compile_wiki_page(task, error_book, group_name):
    """用 LLM 将 raw document 编译为 Wiki Markdown 页面。"""
    constraints_text = ""
    if error_book:
        constraints_text = "\n".join(f"- {c['content']}" for c in error_book)

    page_type = task.get("domain_type") or "通用"
    page_tags_str = ", ".join(task.get("page_tags", [])) or "无"

    prompt = (
        f"你是一个Wiki编辑器。请将以下原始资料编译为规范的Wiki Markdown页面。\n\n"
        f"页面名称: {task['page_title']}\n"
        f"页面类型: {page_type}\n"
        f"相关标签: {page_tags_str}\n\n"
    )
    if error_book:
        prompt += f"编辑约束（必须遵守）:\n{constraints_text}\n\n"
    else:
        prompt += "编辑约束: 无（自由编辑）\n\n"

    prompt += (
        f"原始资料:\n{task['raw_document']}\n\n"
        f"要求:\n"
        f"1. 将原始资料编译为完整的Wiki Markdown页面\n"
        f"2. 遵守上述所有编辑约束（如有）\n"
        f"3. 使用Markdown格式（标题、列表、引用块等）\n"
        f"4. 如果约束要求frontmatter，在页面开头添加YAML frontmatter\n"
        f"5. 只输出Wiki页面的Markdown内容，不要解释\n"
    )

    result = _cached_llm("wiki_compile", [task["task_id"], group_name, constraints_text],
                        lambda: prompt, max_tokens=2000)
    if result:
        return result
    return call_llm(prompt, max_tokens=2000) or ""


# ============================================================
# 3. 主实验流程
# ============================================================

def main():
    os.makedirs(WIKI_PAGES_DIR, exist_ok=True)

    print("=" * 70)
    print("Wiki 编译下游实验")
    print(f"LLM: {'使用 API' if HAS_API else '未配置 API'}")
    print("=" * 70)

    # 1. 生成 Error Books + Golden Standard
    error_books, golden_constraints = generate_error_books()

    # 2. 每组的 Error Book token
    group_tokens = {}
    for name in GROUP_ORDER:
        group_tokens[name] = token_count(error_books[name]) if error_books[name] else 0

    # 3. 为每个任务生成 golden 适用约束（所有组共用同一检查标准）
    golden_applicable = {}
    for task in WIKI_TASKS:
        golden_applicable[task["task_id"]] = get_applicable_constraints(golden_constraints, task)

    print(f"\nGolden Standard: {len(golden_constraints)} 条约束")
    total_golden_checks = sum(len(v) for v in golden_applicable.values())
    print(f"Golden 检查总数（10 任务合计）: {total_golden_checks}")

    # 4. 遍历 10 任务 × 6 组
    all_results = {}
    failure_cases = []

    for task in WIKI_TASKS:
        task_id = task["task_id"]
        print(f"\n--- {task_id}: {task['page_title']} ---")
        all_results[task_id] = {}

        # 该任务的 golden 约束
        task_golden = golden_applicable[task_id]

        for group in GROUP_ORDER:
            error_book = error_books[group]

            # 编译 Wiki 页面（用该组的 Error Book 指导）
            wiki_page = compile_wiki_page(task, error_book, group)

            if not wiki_page:
                print(f"  [{group}] 编译失败")
                all_results[task_id][group] = {
                    "n_golden_checks": len(task_golden),
                    "n_pass": 0, "n_fail": len(task_golden),
                    "n_skip": 0, "error_rate": 1.0,
                    "page_length": 0, "compile_failed": True,
                }
                continue

            # 保存 Wiki 页面
            page_filename = f"{task_id}_{group}.md"
            page_path = os.path.join(WIKI_PAGES_DIR, page_filename)
            with open(page_path, "w", encoding="utf-8") as f:
                f.write(wiki_page)

            # 用 golden standard 检查（所有组用同一标准）
            results, n_pass, n_fail, n_skip, n_total = check_page(
                wiki_page, task_golden, task
            )
            n_evaluated = n_pass + n_fail
            error_rate = n_fail / n_evaluated if n_evaluated > 0 else 0.0

            all_results[task_id][group] = {
                "n_golden_checks": len(task_golden),
                "n_evaluated": n_evaluated,
                "n_pass": n_pass,
                "n_fail": n_fail,
                "n_skip": n_skip,
                "error_rate": round(error_rate, 4),
                "page_length": len(wiki_page),
            }

            status = f"{n_pass}P/{n_fail}F/{n_skip}S (err={error_rate:.2%})"
            print(f"  [{group}] {status}")

            # 收集失败案例
            for r in results:
                if r["passed"] is False:
                    failure_cases.append({
                        "task_id": task_id,
                        "page_title": task["page_title"],
                        "group": group,
                        "constraint_id": r["constraint_id"],
                        "constraint_text": r["constraint_text"],
                        "method": r["method"],
                        "evidence": r["evidence"],
                        "wiki_page_file": page_filename,
                    })

    # 5. 汇总
    print("\n" + "=" * 70)
    print("下游结果汇总表")
    print("=" * 70)

    group_summary = {}
    for group in GROUP_ORDER:
        total_evaluated = 0
        total_fails = 0
        total_skip = 0
        total_golden = 0
        for task_id in all_results:
            r = all_results[task_id].get(group, {})
            total_evaluated += r.get("n_evaluated", 0)
            total_fails += r.get("n_fail", 0)
            total_skip += r.get("n_skip", 0)
            total_golden += r.get("n_golden_checks", 0)

        error_rate = total_fails / total_evaluated if total_evaluated > 0 else 0.0
        group_summary[group] = {
            "error_book_tokens": group_tokens[group],
            "total_golden_checks": total_golden,
            "total_evaluated": total_evaluated,
            "total_fails": total_fails,
            "total_skip": total_skip,
            "error_rate": round(error_rate, 4),
        }

    print(f"{'组别':<8}{'EB Tokens':<12}{'检查数':<10}{'失败':<8}{'跳过':<6}{'Error Rate':<12}")
    for group in GROUP_ORDER:
        s = group_summary[group]
        print(f"{group:<10}{s['error_book_tokens']:<14}{s['total_evaluated']:<12}"
              f"{s['total_fails']:<10}{s['total_skip']:<8}{s['error_rate']:.2%}")

    # 6. 保存结果
    output = {
        "description": "Wiki 编译下游实验：6 组对比 × 10 任务，统一用 Ours 输出作为 golden standard",
        "groups": GROUP_ORDER,
        "n_tasks": len(WIKI_TASKS),
        "error_book_tokens": group_tokens,
        "golden_constraint_count": len(golden_constraints),
        "total_golden_checks": total_golden_checks,
        "group_summary": group_summary,
        "task_results": all_results,
        "n_failure_cases": len(failure_cases),
    }

    with open("wiki_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    with open("wiki_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(failure_cases, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到 wiki_results.json")
    print(f"失败案例已保存到 wiki_failure_cases.json ({len(failure_cases)} 个)")
    print(f"Wiki 页面已保存到 {WIKI_PAGES_DIR}/")

    return output


if __name__ == "__main__":
    main()
