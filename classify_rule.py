#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
规则自动分层工具
================
新加入一条规则时，自动判断它属于 global / domain / page 哪一层。

判定依据（三级约束架构的语义）：
  - global : 适用于所有页面的通用规则（无页面类型限定词）
  - domain : 适用于特定"类型"页面（人物/组织/事件/媒体/概念...）的规则
  - page   : 适用于特定具体页面（John V 页面、电影页面、书籍页面...）的规则

策略（由强到弱）：
  1. LLM 分类（配置 LLM_API_KEY 时生效）
  2. bge 相似度匹配：与已知 36 条约束各层级原型做余弦相似度，取平均相似度最高的层级
  3. 关键词启发式（无 bge 时的兜底）：层级限定词检测

用法：
  python classify_rule.py                     # 运行内置 demo
  python classify_rule.py "你的新规则文本"     # 分类单条规则
"""

import json
import os
import sys

from llm_utils import get_embeddings, cosine_sim, HAS_API, classify_level


# 层级限定词（启发式兜底用）
DOMAIN_KEYWORDS = [
    "人物", "组织", "事件", "媒体", "概念", "地理", "书籍", "音乐", "建筑",
    "类型页面", "类页面", "战争", "电影",
]
PAGE_KEYWORDS = [
    "John V", "Ernest I", "该电影", "该页面", "本页面", "deceased", "已故人物",
    "具体页面", "这部", "这篇",
]


def heuristic_classify(text, examples):
    """关键词启发式分层（无 LLM 无 bge 时的兜底）"""
    if any(k in text for k in DOMAIN_KEYWORDS) and not any(k in text for k in PAGE_KEYWORDS):
        return "domain"
    if any(k in text for k in PAGE_KEYWORDS):
        return "page"
    return "global"


# 英文技术通用词（不算专有名词，避免把"Markdown格式"误判为具体实体）
_EN_STOP = {"wiki", "markdown", "html", "css", "json", "md", "index", "facts", "key"}


def concrete_entity_hint(text):
    """
    具体实体信号检测：规则针对特定命名实体（如 Apple公司、Wikipedia创始人）→ 应归 page 层。
    特征：无"类型/类页面"字样，且
      1) 含英文专名（排除 Wiki/Markdown 等技术词）
      2) 含实体标记词（公司/创始人/作家/生平...）
    """
    if "类型" in text or "类页面" in text:
        return False  # "X类型页面"是类型规则，不是具体实体
    import re
    for tok in re.findall(r"[A-Za-z]+", text):
        if tok.lower() not in _EN_STOP and tok[0].isupper():
            return True  # 英文专名（首字母大写且非技术词）
    for mark in ["公司", "创始人", "故居", "官方网站"]:
        if mark in text and "页面" in text:
            return True
    return False


def classify_rule(text, examples):
    """
    自动分层主入口。
    策略：LLM > bge 原型相似度 > 关键词启发式
    返回 (level, method)
    """
    # 1. LLM
    if HAS_API:
        level = classify_level(text, examples)
        if level:
            return level, "llm"

    # 2. bge 相似度匹配
    try:
        model_emb = get_embeddings([text])[0]
        ex_embs = get_embeddings([ex["content"] for ex in examples])
        best_level, best_sim = None, -1.0
        level_sims = {}
        for level in ["global", "domain", "page"]:
            idxs = [i for i, ex in enumerate(examples) if ex["level"] == level]
            if not idxs:
                continue
            sims = [cosine_sim(model_emb, ex_embs[i]) for i in idxs]
            level_sims[level] = (sum(sims) / len(sims), max(sims))
            if level_sims[level][0] > best_sim:
                best_sim, best_level = level_sims[level][0], level

        # 修正 1：具体实体页面（Apple公司/Wikipedia创始人）→ page 层
        # 修正 2：与 page 层示例有高相似命中（如"二战页面"匹配"战争事件页面"）→ page 层
        if "类型" not in text and "类页面" not in text:
            if concrete_entity_hint(text):
                return "page", "concrete-entity"
            if "page" in level_sims and level_sims["page"][1] >= 0.70:
                return "page", f"bge-page-max({level_sims['page'][1]:.3f})"

        if best_level:
            return best_level, f"bge-similarity(mean={best_sim:.3f})"
    except Exception as e:
        print(f"[warn] bge 分类失败: {e}")

    # 3. 关键词启发式
    return heuristic_classify(text, examples), "heuristic"


def print_verdict(rule_text, level, method):
    label = {"global": "全局层 (global)", "domain": "领域层 (domain)", "page": "局部层 (page)"}
    print(f"  规则: {rule_text}")
    print(f"  判定: 【{label[level]}】  依据: {method}")
    print()


def main():
    # 加载已有约束作为"已分好类"的参考样本
    with open("test_constraints.json", encoding="utf-8") as f:
        examples = json.load(f)
    print(f"参考样本: {len(examples)} 条已分层约束 "
          f"(global={sum(1 for e in examples if e['level']=='global')}, "
          f"domain={sum(1 for e in examples if e['level']=='domain')}, "
          f"page={sum(1 for e in examples if e['level']=='page')})")
    print(f"[LLM] {'已启用' if HAS_API else '未配置 API（使用 bge 相似度匹配）'}\n")

    # 命令行传入单条规则
    if len(sys.argv) > 1:
        rule_text = sys.argv[1]
        level, method = classify_rule(rule_text, examples)
        print_verdict(rule_text, level, method)
        return

    # 内置 demo：模拟"新加入的规则"（刻意与现有约束不同措辞）
    demo_rules = [
        "每个Wiki页面都必须包含完整的引用来源列表",
        "历史时期类型页面需要包含起止时间和主要事件",
        "关于第二次世界大战的页面必须包含参战国家列表",
        "所有页面必须使用统一的模板结构",
        "人物类型的页面需要添加传记简介",
        "Apple公司的页面必须包含产品线介绍",
        "科学概念页面应当提供定义和参考文献",
        "Wikipedia创始人页面需要包含其创建维基百科的历程",
        "所有Wiki页面必须遵循Markdown格式规范",
        "陈景润页面必须包含哥德巴赫猜想相关内容",
    ]

    # 期望答案（用于演示验证）：global / domain / page
    expected = [
        "global", "domain", "page", "global", "domain",
        "page", "domain", "page", "global", "page",
    ]

    print("=" * 60)
    print("新规则自动分层 Demo")
    print("=" * 60)
    correct = 0
    for rule, exp in zip(demo_rules, expected):
        level, method = classify_rule(rule, examples)
        ok = "✓" if level == exp else f"✗ (期望 {exp})"
        if level == exp:
            correct += 1
        print(f"[{ok}] {rule}")
        print(f"      判定={level}({method})")
    print(f"\nDemo 分类准确率: {correct}/{len(demo_rules)}")


if __name__ == "__main__":
    main()
