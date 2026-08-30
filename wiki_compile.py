#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wiki 编译下游实验
=================
评估不同 Error Book 组别对 Wiki 页面编译质量的影响。

完整实验流程（与规范一致）：
  1. 准备任务集（10 个 raw documents）
  2. 生成 6 组 Error Book（Original / Random / Ours / Dedup Only / Conflict Only / No Error Book）
  3. 统一调用 LLM（相同模型、温度、输出格式）
  4. 保存页面到 outputs/{group}/{task_id}_{page_name}.md
  5. 统一 Checker 检查（规则 + AI Judge）
  6. 统计结果：Error Rate、Token、失败案例

实验公平性控制：
  - 同一批 raw documents
  - 同一个 LLM（相同模型/温度/输出格式）
  - 相同页面任务（不允许跳过困难页面）
  - Random Drop 保留数量与 Ours 相同
  - 所有页面用同一套 checker 评价
  - 保存 prompts、随机种子、模型参数，结果可复现

输出：
  outputs/                         : 各组页面 + prompt + 配置
  wiki_results.json                : 完整结果
  wiki_failure_cases.json          : 结构化失败案例
"""

import json
import hashlib
import os
import random
from datetime import datetime

import tiktoken

from experiment import (
    DEDUP_SIM_THRESHOLD,
    CONFLICT_SIM_LOW,
    CONFLICT_SIM_HIGH,
    dedup,
    detect_conflicts,
    resolve_conflicts,
    token_count,
)
from llm_utils import HAS_API, call_llm, _load_dotenv, _cached_llm, LLM_MODEL
from wiki_tasks import WIKI_TASKS, get_applicable_constraints, get_gold_requirements_for_task
from wiki_checker import check_page

_load_dotenv()

OUTPUTS_DIR = "outputs"
RD_SEED = 42
GROUP_ORDER = ["NEB", "ORIG", "RD", "DO", "CO", "OURS"]

enc = tiktoken.get_encoding("cl100k_base")


# ============================================================
# 1. 生成 6 组 Error Book + Golden Standard
# ============================================================

def generate_error_books():
    """运行 pipeline 生成各组的 Error Book。Ours 组输出同时作为 golden standard。"""
    with open("test_constraints.json", encoding="utf-8") as f:
        original = json.load(f)

    # OURS: Full pipeline（冲突消解 v1=删除策略）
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

    return books, ours_final


# ============================================================
# 2. Wiki 页面编译
# ============================================================

def build_compile_prompt(task, error_book):
    """构造编译 prompt（同时返回纯约束文本，便于保存）。"""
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
    return prompt, constraints_text


def compile_wiki_page(task, error_book, group_name):
    """用 LLM 将 raw document 编译为 Wiki Markdown 页面。

    缓存键必须覆盖 prompt 的全部决定性输入（含 raw_document）。
    历史缺陷：旧键只含 (task_id, group, constraints_text)，不含 raw_document——
    更换任务集但复用 task_id 时（NEB 组约束恒为空），会命中旧任务集的陈旧缓存页面。
    现改为完整 prompt 的 md5 哈希，任何输入变化都会生成新键。
    """
    prompt, constraints_text = build_compile_prompt(task, error_book)
    prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()

    result = _cached_llm("wiki_compile", [group_name, prompt_hash],
                        lambda: prompt, max_tokens=2000)
    if result:
        return result
    return call_llm(prompt, max_tokens=2000) or ""


# ============================================================
# 3. 主实验流程
# ============================================================

def main():
    print("=" * 70)
    print("Wiki 编译下游实验")
    print(f"LLM: {'使用 API' if HAS_API else '未配置 API'} ({LLM_MODEL})")
    print("=" * 70)

    # 1. 生成 Error Books + Golden Standard
    error_books, golden_constraints = generate_error_books()

    # 2. 每组的 Error Book token
    group_tokens = {}
    for name in GROUP_ORDER:
        group_tokens[name] = token_count(error_books[name]) if error_books[name] else 0

    # 3. 为每个任务生成 golden 适用约束（所有组共用同一检查标准）
    # 实验审计 2 修复：从"OURS 管线 get_applicable_constraints 输出"改为"独立 Gold"
    golden_applicable = {}
    for task in WIKI_TASKS:
        golden_applicable[task["task_id"]] = get_gold_requirements_for_task(task)

    print(f"\nIndependent Gold: 每个任务独立列出合计 {sum(len(v) for v in golden_applicable.values())} 条要求")
    total_golden_checks = sum(len(v) for v in golden_applicable.values())
    print(f"Gold 检查总数（10 任务合计）: {total_golden_checks}")

    # 4. 遍历 10 任务 × 6 组
    all_results = {}
    failure_cases = []
    prompts_saved = {}  # group -> task_id -> prompt

    for task in WIKI_TASKS:
        task_id = task["task_id"]
        page_id = f"{task_id}_{task['page_name']}"
        print(f"\n--- {task_id}: {task['page_title']} ---")
        all_results[task_id] = {}

        task_golden = golden_applicable[task_id]

        for group in GROUP_ORDER:
            error_book = error_books[group]

            # 编译 Wiki 页面
            wiki_page = compile_wiki_page(task, error_book, group)

            # 保存输出目录
            group_dir = os.path.join(OUTPUTS_DIR, group)
            prompt_dir = os.path.join(group_dir, "prompts")
            os.makedirs(group_dir, exist_ok=True)
            os.makedirs(prompt_dir, exist_ok=True)

            # 保存 prompt
            prompt, _ = build_compile_prompt(task, error_book)
            prompt_filename = f"{task_id}.txt"
            prompt_path = os.path.join(prompt_dir, prompt_filename)
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write(prompt)
            prompts_saved.setdefault(group, {})[task_id] = prompt_path

            if not wiki_page:
                print(f"  [{group}] 编译失败")
                all_results[task_id][group] = {
                    "n_golden_checks": len(task_golden),
                    "n_evaluated": len(task_golden),
                    "n_pass": 0, "n_fail": len(task_golden),
                    "n_skip": 0, "error_rate": 1.0,
                    "page_length": 0, "compile_failed": True,
                }
                # 保存空页面占位
                page_path = os.path.join(group_dir, f"{page_id}.md")
                with open(page_path, "w", encoding="utf-8") as f:
                    f.write("")
                continue

            # 保存 Wiki 页面
            page_filename = f"{page_id}.md"
            page_path = os.path.join(group_dir, page_filename)
            with open(page_path, "w", encoding="utf-8") as f:
                f.write(wiki_page)

            # 用 golden standard 检查（所有组用同一标准）
            results, n_pass, n_fail, n_skip, n_total = check_page(
                wiki_page, task_golden, task, page_id=page_id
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
                "page_file": page_filename,
            }

            status = f"{n_pass}P/{n_fail}F/{n_skip}S (err={error_rate:.2%})"
            print(f"  [{group}] {status}")

            # 收集失败案例（结构化）
            for r in results:
                if r["status"] == "violated":
                    failure_cases.append({
                        "page_id": r["page_id"],
                        "task_id": task_id,
                        "page_title": task["page_title"],
                        "group": group,
                        "constraint_id": r["constraint_id"],
                        "constraint": r["constraint"],
                        "status": r["status"],
                        "evidence": r["evidence"],
                        "severity": r["severity"],
                        "method": r["method"],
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

    # 6. 保存实验配置
    experiment_config = {
        "description": "Wiki 编译下游实验：6 组对比 × 10 任务",
        "created_at": datetime.now().isoformat(),
        "llm_model": LLM_MODEL,
        "has_api": HAS_API,
        "random_seed": RD_SEED,
        "groups": GROUP_ORDER,
        "n_tasks": len(WIKI_TASKS),
        "golden_constraint_count": len(golden_constraints),
        "total_golden_checks": total_golden_checks,
        "dedup_sim_threshold": DEDUP_SIM_THRESHOLD,
        "conflict_sim_low": CONFLICT_SIM_LOW,
        "conflict_sim_high": CONFLICT_SIM_HIGH,
        "task_distribution": {
            "人物": sum(1 for t in WIKI_TASKS if t["domain_type"] == "人物"),
            "组织": sum(1 for t in WIKI_TASKS if t["domain_type"] == "组织"),
            "媒体": sum(1 for t in WIKI_TASKS if t["domain_type"] == "媒体"),
            "产品": sum(1 for t in WIKI_TASKS if t["domain_type"] == "产品"),
            "项目": sum(1 for t in WIKI_TASKS if t["domain_type"] == "项目"),
        },
    }
    config_path = os.path.join(OUTPUTS_DIR, "experiment_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, ensure_ascii=False, indent=2)

    # 7. 保存结果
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
        "config": experiment_config,
    }

    with open("wiki_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    with open("wiki_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(failure_cases, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到 wiki_results.json")
    print(f"失败案例已保存到 wiki_failure_cases.json ({len(failure_cases)} 个)")
    print(f"页面与 prompt 已保存到 {OUTPUTS_DIR}/")

    return output


if __name__ == "__main__":
    main()
