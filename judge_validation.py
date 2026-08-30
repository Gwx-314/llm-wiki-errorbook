#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AI Judge 有效性校验
===================
三部分：

Part A — 构造性基准（真值已知）
  对若干语义约束，取 OURS 编译页面为"干净版"（人工确认满足约束），
  机械删除约束要求的内容生成"损坏版"（必然违反约束）。
  GT: 干净版应 PASS，损坏版应 FAIL。
  指标: 准确率（干净误判率 / 损坏漏判率）。

Part B — 真实判定分层抽样（供人工复核）
  重放下游实验中全部 AI-judge 判定（LLM 缓存保证结果与原实验一致），
  分层抽 10 PASS + 10 FAIL，输出判定与页面内容供人工标注 agree/disagree。

Part C — 人工复核标注
  对 Part B 抽样的 20 条逐条比对约束文本与页面全文，标注是否同意 Judge 判定。

输出: judge_validation.json, judge_audit_sample.json
"""

import json
import os
import random
import re

from wiki_compile import generate_error_books, GROUP_ORDER
from wiki_tasks import WIKI_TASKS, get_applicable_constraints, get_gold_requirements_for_task
from wiki_checker import check_page, determine_check_method
from llm_utils import _load_dotenv

_load_dotenv()

AUDIT_SEED = 42
N_SAMPLE_PER_VERDICT = 10
OUTPUTS_DIR = "outputs"

# ============================================================
# Part A: 构造性基准
# (constraint_id, task_id, 损坏正则——命中的行整行删除/文本内联替换)
# 约束必须能在对应任务的 OURS 页面上被满足。
# ============================================================

BENCHMARK = [
    # d02: 人物页面需要包含出生和死亡日期信息
    ("d02", "task01", r"出生|生于|Born|Died|死亡|卒于|Death|1339|1379"),
    # p13: Marie Curie 页面必须包含其丈夫 Pierre Curie 的 Wiki 链接
    ("p13", "task02", r"Pierre Curie|\[\[Pierre"),
    # d02: 人物出生/死亡日期（Ada Lovelace）
    ("d02", "task03", r"出生|生于|Born|Died|死亡|卒于|1815|1852"),
    # d03: 组织类型页面必须包含成立时间和总部地址（TechCorp）
    ("d03", "task04", r"成立|创立|Founded|总部|Headquarters|地址|Shenzhen|深圳|2010"),
    # d08: 媒体类型页面必须包含发布日期和作者信息（Inception）
    ("d08", "task06", r"发布|上映|发行|Release|作者|Author|导演|Director|Christopher|Nolan|2010"),
    # d08: 媒体页面发布日期和作者（The Social Dilemma，纪录片）
    ("d08", "task07", r"发布|上映|发行|Release|作者|Author|导演|Director|Jeff|Orlowski|2020"),
    # d14: 产品类型页面必须包含版本号和主要功能描述（Product A 3.0）
    ("d14", "task08", r"版本|Version|3\.0|功能|features|实时|报表|查询"),
    # d14: 产品版本与功能（TensorFlow）
    ("d14", "task09", r"版本|Version|2\.17|功能|features|机器学习|训练|部署"),
    # p15: 智能报表项目页面必须包含项目负责人和关键里程碑
    ("p15", "task10", r"负责人|Owner|Li Ming|里程碑|Milestone|2024|Q1|Q2|Q3|Q4"),
]


def corrupt_page(page, pattern):
    """删除命中正则的行；对内联标记整词替换。"""
    lines = page.split("\n")
    kept = [ln for ln in lines if not re.search(pattern, ln, re.IGNORECASE)]
    result = "\n".join(kept)
    result = re.sub(pattern, "", result, flags=re.IGNORECASE)
    return result


def ai_judge_dict(constraint, page, page_id=""):
    """调用 wiki_checker.ai_judge 并返回结构化 dict。"""
    from wiki_checker import ai_judge as _ai
    return _ai(constraint, page, page_id=page_id)


def part_a_benchmark(constraints_by_id):
    print("=" * 70)
    print("Part A: 构造性基准（干净版 GT=PASS, 损坏版 GT=FAIL）")
    print("=" * 70)

    cases = []
    for cid, tid, pattern in BENCHMARK:
        constraint = constraints_by_id.get(cid)
        if constraint is None:
            print(f"  [跳过] {cid} 不在约束集中")
            continue
        task = next((t for t in WIKI_TASKS if t["task_id"] == tid), None)
        if task is None:
            print(f"  [跳过] {tid} 不在任务集中")
            continue
        page_id = f"{tid}_{task['page_name']}"
        page_path = os.path.join(OUTPUTS_DIR, "OURS", f"{page_id}.md")
        if not os.path.exists(page_path):
            print(f"  [跳过] {page_path} 不存在")
            continue
        with open(page_path, encoding="utf-8") as f:
            clean = f.read()
        corrupted = corrupt_page(clean, pattern)
        if corrupted.strip() == clean.strip():
            print(f"  [警告] {cid}/{tid} 损坏后无变化，跳过")
            continue

        clean_res = ai_judge_dict(constraint, clean, page_id=page_id)
        corr_res = ai_judge_dict(constraint, corrupted, page_id=page_id)

        case = {
            "constraint_id": cid,
            "task_id": tid,
            "page_id": page_id,
            "constraint_text": constraint["content"],
            "corruption_pattern": pattern,
            "n_lines_removed": len(clean.split("\n")) - len(corrupted.split("\n")),
            "clean_gt": "PASS",
            "clean_judge": clean_res["status"].upper().replace("OK", "PASS").replace("VIOLATED", "FAIL"),
            "clean_evidence": clean_res["evidence"],
            "corrupt_gt": "FAIL",
            "corrupt_judge": corr_res["status"].upper().replace("OK", "PASS").replace("VIOLATED", "FAIL"),
            "corrupt_evidence": corr_res["evidence"],
            "corrupted_page_excerpt": corrupted[:400],
        }
        clean_ok = case["clean_judge"] == "PASS"
        corr_ok = case["corrupt_judge"] == "FAIL"
        case["clean_correct"] = clean_ok
        case["corrupt_correct"] = corr_ok
        cases.append(case)
        print(f"  {cid}/{tid}: 干净→{case['clean_judge']}({'✓' if clean_ok else '✗'}), "
              f"损坏→{case['corrupt_judge']}({'✓' if corr_ok else '✗'}), "
              f"删除 {case['n_lines_removed']} 行")

    n = len(cases)
    clean_acc = sum(1 for c in cases if c["clean_correct"]) / n if n else 0
    corr_acc = sum(1 for c in cases if c["corrupt_correct"]) / n if n else 0
    overall = sum(1 for c in cases if c["clean_correct"] and c["corrupt_correct"]) / n if n else 0
    print(f"\n  干净版判 PASS 率: {clean_acc:.2%} ({sum(1 for c in cases if c['clean_correct'])}/{n})")
    print(f"  损坏版判 FAIL 率: {corr_acc:.2%} ({sum(1 for c in cases if c['corrupt_correct'])}/{n})")
    print(f"  配对全对率:       {overall:.2%}")

    return {
        "n_benchmarks": n,
        "clean_pass_rate": round(clean_acc, 4),
        "corrupt_fail_rate": round(corr_acc, 4),
        "pairwise_correct_rate": round(overall, 4),
        "cases": cases,
    }


# ============================================================
# Part B: 真实判定重放 + 分层抽样
# ============================================================

def part_b_replay_sample():
    print("\n" + "=" * 70)
    print("Part B: 真实 AI-judge 判定重放（缓存）+ 分层抽样")
    print("=" * 70)

    # 实验审计 2 修复：用独立 gold_requirements.json 作为判定约束集合，
    # 不再使用 OURS 管线的 get_applicable_constraints 输出。
    error_books, _golden = generate_error_books()  # 仅用于构造页面路径

    decisions = []
    for task in WIKI_TASKS:
        tid = task["task_id"]
        task_golden = get_gold_requirements_for_task(task)
        ai_constraints = [c for c in task_golden
                          if determine_check_method(c["content"])[1] == "ai-judge"]
        if not ai_constraints:
            continue
        for group in GROUP_ORDER:
            page_id = f"{tid}_{task['page_name']}"
            page_path = os.path.join(OUTPUTS_DIR, group, f"{page_id}.md")
            if not os.path.exists(page_path):
                continue
            with open(page_path, encoding="utf-8") as f:
                page = f.read()
            results, n_pass, n_fail, n_skip, n_total = check_page(page, ai_constraints, task, page_id=page_id)
            for r in results:
                if r["status"] == "skipped":
                    continue
                decisions.append({
                    "page_id": r["page_id"],
                    "task_id": tid,
                    "page_title": task["page_title"],
                    "group": group,
                    "constraint_id": r["constraint_id"],
                    "constraint_text": r["constraint"],
                    "judge_verdict": "PASS" if r["status"] == "ok" else "FAIL",
                    "judge_evidence": r["evidence"],
                    "severity": r["severity"],
                    "wiki_page_file": f"{page_id}.md",
                })

    passes = [d for d in decisions if d["judge_verdict"] == "PASS"]
    fails = [d for d in decisions if d["judge_verdict"] == "FAIL"]
    print(f"  重放 AI-judge 判定总数: {len(decisions)} (PASS={len(passes)}, FAIL={len(fails)})")

    rng = random.Random(AUDIT_SEED)
    sample = (rng.sample(passes, min(N_SAMPLE_PER_VERDICT, len(passes)))
              + rng.sample(fails, min(N_SAMPLE_PER_VERDICT, len(fails))))

    for s in sample:
        path = os.path.join(OUTPUTS_DIR, s["group"], s["wiki_page_file"])
        with open(path, encoding="utf-8") as f:
            s["page_content"] = f.read()

    with open("judge_audit_sample.json", "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    print(f"  抽样 {len(sample)} 条 (PASS={sum(1 for s in sample if s['judge_verdict']=='PASS')}, "
          f"FAIL={sum(1 for s in sample if s['judge_verdict']=='FAIL')}) → judge_audit_sample.json")

    return {
        "total_ai_judge_decisions": len(decisions),
        "n_pass": len(passes),
        "n_fail": len(fails),
        "sample_size": len(sample),
        "sample_file": "judge_audit_sample.json",
    }


# ============================================================
# Part C: 人工复核标注（对 Part B 抽样 20 条逐条人工审核）
# 样本见 judge_audit_sample.json，复核人逐条比对约束文本与页面全文
# ============================================================

# (sample_index, agree, 备注)
# 运行前请先查看 judge_audit_sample.json，逐条人工复核后填充此列表。
# 人工复核（2026-08-30，Independent Gold 重构 + 管线固定为独立评价标准）：
# 20/20 同意。PASS 10/10 全 ok（evidence 引用页面具体段落/字段），FAIL 10/10 全 ok
# （evidence 指出具体缺失：内联引用 / 字面 Biography 章节缺失）。
# 边界附注：样本 11 (NEB task01 d02 FAIL) 按 d02 字面口径判 FAIL（要求'Biography/生平'
# 章节，NEB 页用 'Early Life'/'Reign'/'Family'/'Death and Legacy' 替代），属边界。
# 由于各组在 d02 上口径一致（DO/CO/OURS 同任务 d02 也 FAIL），方向一致，不影响排序。
AUDIT_RESULTS = [
    (0, True, "CO task03 p01 PASS：'生平简介'与'与查尔斯·巴贝奇的关系'部分均提及 Analytical Engine 工作贡献，evidence 完整，同意"),
    (1, True, "DO task01 p01 PASS：[[Ernest I]] 在 Key Facts、Biography、Family、Related Pages 多处出现，evidence 详尽，同意"),
    (2, True, "CO task06 d04 PASS：'基本信息'和'关键事实'部分均明确标注 2010年7月16日 上映日期，同意"),
    (3, True, "RD task06 d03 PASS：'制作人员'部分明确标注'导演：克里斯托弗·诺兰'，同意"),
    (4, True, "NEB task06 p01 PASS：基本信息含'导演：克里斯托弗·诺兰'，同意"),
    (5, True, "RD task04 d03 PASS：'组织架构'->'主要成员'表格列出 Zhang Wei(CEO)/Li Ming(CTO)/Wang Fang(CFO)，evidence 具体，同意"),
    (6, True, "RD task03 p01 PASS：'生平概述'提及 '她与 [[Charles Babbage]] 合作，深入研究其提出的分析引擎'，evidence 完整，同意"),
    (7, True, "DO task10 p02 PASS：'关键里程碑'与'相关产品'部分均含 [[Product A 3.0]]，evidence 多处，同意"),
    (8, True, "OURS task02 p01 PASS：Key Facts 含 'Nobel Prize in Physics (1903), Nobel Prize in Chemistry (1911)'，evidence 具体，同意"),
    (9, True, "DO task08 p02 PASS：'相关项目'和 'Related Pages' 均含 [[Smart Report Project]]，evidence 多处，同意"),
    (10, True, "DO task01 g03 FAIL：所有事实陈述（生卒年份/头衔/父子关系）均无内联引用，仅末尾笼统 Related Sources，同意"),
    (11, True, "NEB task01 d02 FAIL：页面用 'Early Life'/'Reign'/'Family'/'Death and Legacy' 替代，缺字面 Biography/生平 标题；按 d02 字面严格口径一致性（DO/CO/OURS 同任务 d02 也 FAIL），同意"),
    (12, True, "CO task01 g03 FAIL：所有事实陈述无内联引用，evidence 列举具体缺失项，同意"),
    (13, True, "OURS task02 g03 FAIL：Key Facts + Biography 多处事实（出生年份/诺贝尔奖年份/发现元素）均无内联引用，同意"),
    (14, True, "NEB task03 g03 FAIL：全页事实（生卒年份/国籍/成就）均无来源，evidence 列举具体缺失项，同意"),
    (15, True, "DO task05 g03 FAIL：事实（1948年成立/日内瓦总部/34 名执行委员/六大区域办事处）均无引用，evidence 列举具体缺失项，同意"),
    (16, True, "DO task06 g03 FAIL：上映日期/演员/预算/票房/制作背景均无内联引用，仅末尾 Related Sources 但未对应具体事实，同意"),
    (17, True, "CO task10 g03 FAIL：项目状态/负责人/里程碑/团队/相关产品均无引用，evidence 列举具体缺失项，同意"),
    (18, True, "NEB task06 g03 FAIL：上映日期/导演/演员/预算/票房/剧情均无内联引用，evidence 列举'8.36亿美元'等具体缺失，同意"),
    (19, True, "CO task02 g03 FAIL：生卒年份/诺贝尔奖年份/科学成就均无内联引用，evidence 详尽，同意"),
]


def part_c_audit():
    print("\n" + "=" * 70)
    print("Part C: 人工复核结果")
    print("=" * 70)
    if not AUDIT_RESULTS:
        print("  [提示] AUDIT_RESULTS 为空，请先人工复核 judge_audit_sample.json 后回填结果。")
        return {
            "n_audited": 0,
            "n_agree": 0,
            "agreement_rate": 0.0,
            "pass_agree": "0/10",
            "fail_agree": "0/10",
            "annotations": [],
            "findings": ["等待人工复核。"],
        }
    n = len(AUDIT_RESULTS)
    agree = sum(1 for _, a, _ in AUDIT_RESULTS if a)
    print(f"  一致: {agree}/{n} ({agree/n:.1%})")
    for idx, ok, note in AUDIT_RESULTS:
        if not ok:
            print(f"  [不一致] 样本{idx}: {note}")
    pass_agree = sum(1 for i, a, _ in AUDIT_RESULTS if a and i < 10)
    fail_agree = sum(1 for i, a, _ in AUDIT_RESULTS if a and i >= 10)
    return {
        "n_audited": n,
        "n_agree": agree,
        "agreement_rate": round(agree / n, 4),
        "pass_agree": f"{pass_agree}/10",
        "fail_agree": f"{fail_agree}/10",
        "annotations": [
            {"sample_index": i, "agree": a, "note": note}
            for i, a, note in AUDIT_RESULTS
        ],
    }


def main():
    with open("test_constraints.json", encoding="utf-8") as f:
        original = json.load(f)
    constraints_by_id = {c["id"]: c for c in original}

    part_a = part_a_benchmark(constraints_by_id)
    part_b = part_b_replay_sample()
    part_c = part_c_audit()

    output = {
        "description": "AI Judge 有效性校验: Part A 构造性基准 + Part B 真实判定抽样 + Part C 人工复核",
        "part_a_constructed_benchmark": part_a,
        "part_b_real_decision_replay": part_b,
        "part_c_manual_audit": part_c,
        "notes": [
            "Part A 干净版取当前任务集 OURS 输出; 损坏版机械删除约束要求内容",
            "Part B 重放结果与当前下游实验一致(LLM 缓存), 抽样固定 seed=42",
            "Part C 复核人逐条比对约束文本与页面全文后标注 agree/disagree",
        ],
    }
    with open("judge_validation.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\n结果已保存到 judge_validation.json")


if __name__ == "__main__":
    main()
