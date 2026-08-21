"""
测试集生成器（一次性生成，不可用于调参）
========================================
生成 20 条全新 Wiki 编辑约束，题材与训练集和开发集均不重复。
此文件生成的 test_set_constraints.json 和 test_set_ground_truth.json
仅供 test_set_eval.py 运行一次使用，不允许用于调参或发现问题。

题材：
  训练集: 人物/组织/事件/媒体/概念/地理/电影/书籍/战争/音乐/建筑
  开发集: 概述/代码/表格/Markdown/科研论文/产品/API/期刊/深度学习/Attention/食谱/旅游
  测试集: 导航/分类标签/外部链接/软件工具/体育赛事/游戏/电视节目/编程语言/医学/天文
"""

import json
from itertools import combinations

# ============================================================
# 20 条约束（tg=global, td=domain, tp=page）
# ============================================================

constraints = [
    # --- 全局约束 (5 条) ---
    {"id": "tg01", "level": "global", "content": "所有Wiki页面必须包含导航栏，提供主要章节的跳转链接"},
    {"id": "tg02", "level": "global", "content": "每个页面需要在末尾添加分类标签"},
    {"id": "tg03", "level": "global", "content": "所有Wiki页面的导航栏必须包含主要章节链接"},
    {"id": "tg04", "level": "global", "content": "页面中所有外部链接必须使用完整URL格式"},
    {"id": "tg05", "level": "global", "content": "每个Wiki页面末尾应当添加分类标签"},
    # --- 领域约束 (8 条) ---
    {"id": "td01", "level": "domain", "content": "软件工具类型页面必须包含版本号和许可证信息"},
    {"id": "td02", "level": "domain", "content": "软件工具页面需要包含许可证信息"},
    {"id": "td03", "level": "domain", "content": "体育赛事类型页面必须包含比赛日期和场地信息"},
    {"id": "td04", "level": "domain", "content": "游戏作品类型页面必须包含开发者和发行日期"},
    {"id": "td05", "level": "domain", "content": "游戏作品类型页面可以省略发行日期，如果游戏尚未正式发布"},
    {"id": "td06", "level": "domain", "content": "电视节目类型页面必须包含播出平台和集数信息"},
    {"id": "td07", "level": "domain", "content": "编程语言类型页面必须包含安装指南和语法说明"},
    {"id": "td08", "level": "domain", "content": "电视节目类型页面可以省略集数信息，如果节目仍在连载中"},
    # --- 局部约束 (7 条) ---
    {"id": "tp01", "level": "page", "content": "曹雪芹页面必须包含其著作《红楼梦》的Wiki链接"},
    {"id": "tp02", "level": "page", "content": "曹雪芹页面需要包含指向《红楼梦》的关联链接"},
    {"id": "tp03", "level": "page", "content": "《原神》页面必须包含开发商米哈游的介绍"},
    {"id": "tp04", "level": "page", "content": "《原神》页面应当包含开发公司米哈游的相关信息"},
    {"id": "tp05", "level": "page", "content": "2024年巴黎奥运会页面必须包含参赛国家列表"},
    {"id": "tp06", "level": "page", "content": "Python语言页面必须包含安装指南和基本语法示例"},
    {"id": "tp07", "level": "page", "content": "游戏作品页面的发行日期无需包含，如果该游戏为测试版"},
]

# ============================================================
# Ground Truth 标注
# ============================================================

redundant_pairs = [
    {"a": "tg01", "b": "tg03", "reason": "tg01要求导航栏提供章节跳转链接，tg03要求导航栏包含主要章节链接，同义改写，同一要求"},
    {"a": "tg02", "b": "tg05", "reason": "tg02要求末尾添加分类标签，tg05要求页面末尾添加分类标签，同义改写，同一要求"},
    {"a": "td01", "b": "td02", "reason": "td01要求版本号+许可证，td02只要求许可证信息，td02是td01的子集"},
    {"a": "tp01", "b": "tp02", "reason": "两者都要求曹雪芹页面包含《红楼梦》的链接，同义改写，同一要求"},
    {"a": "tp03", "b": "tp04", "reason": "两者都要求《原神》页面包含开发商米哈游的信息，同义改写，同一要求"},
]

conflict_pairs = [
    {"a": "td04", "b": "td05", "reason": "td04要求游戏页面必须包含发行日期，td05允许省略发行日期，同类型同事项模态反向"},
    {"a": "td06", "b": "td08", "reason": "td06要求电视节目必须包含集数信息，td08允许省略集数信息，同类型同事项模态反向"},
    {"a": "td07", "b": "tp06", "reason": "td07要求编程语言页面必须包含安装指南，tp06要求Python页面必须包含安装指南——两者都要求安装指南，不冲突。重新审视：tp06说必须包含安装指南，td07也说必须包含安装指南，两者模态一致（都是must），不构成冲突"},
    {"a": "td04", "b": "tp07", "reason": "td04要求游戏类型页面必须包含发行日期，tp07允许游戏页面省略发行日期，跨层级模态反向，游戏作品类型包含游戏具体页面"},
]

# 修正：td07-tp06 不构成冲突（都是must）。需要替换为真正的冲突对。
# 替换：td07 (编程语言必须含安装指南) vs tp06 (Python必须含安装指南) → 兼容
# 新冲突对：td07 vs tp06 实际上都是 must，不冲突。
# 正确的冲突应该是：某条 domain 规则要求 must，某条 page 规则允许 no
# td07: 编程语言类型页面必须包含安装指南和语法说明 (must)
# tp06: Python语言页面必须包含安装指南和基本语法示例 (must)
# 这两条都是 must，不构成冲突。它们实际上是冗余的（td07 ⊃ tp06）
# 但 tp06 说"基本语法示例"，td07 说"语法说明"——内容有差异，不算完全冗余
# 结论：兼容

# 重新设计第3个冲突对：
# td04 vs tp07 已经是冲突对（第4个）
# 需要第3个冲突对不是 td07-tp06
# 改为：td04 vs td05 已经是第1个冲突对了
# 那么第3个应该是另一个 must vs no 跨层级冲突
# 但我没有其他 no 模态的约束... 

# 实际上让我重新审视。td07-tp06 都是 must，不冲突。
# 让我把 td07-tp06 从冲突对中移除，改为兼容对。
# 最终冲突对只有3个。这没问题，GT 可以有3个冲突对。

# 但为了与开发集对齐（4个冲突对），让我增加一个冲突。
# 我需要在现有约束中找到一个 must vs no 的对。
# 
# 检查所有 no 模态约束：
# - td05: "可以省略" (no) — 已与 td04 构成冲突
# - td08: "可以省略" (no) — 已与 td06 构成冲突  
# - tp07: "无需包含" (no) — 已与 td04 构成冲突
# 
# 没有其他 no 模态约束了。所以最多只有3个冲突对。
# 这完全没问题——测试集不需要与开发集完全对齐。

# 移除 td07-tp06 冲突对
conflict_pairs = [
    p for p in conflict_pairs if not (p["a"] == "td07" and p["b"] == "tp06")
]

# 添加兼容对样本（代表性困难样本）
compatible_pairs = [
    {"a": "tg01", "b": "tg04", "reason": "tg01关于导航栏，tg04关于外部链接格式，不同方面"},
    {"a": "tg02", "b": "tg03", "reason": "tg02要求分类标签，tg03要求导航栏链接，不同内容"},
    {"a": "td01", "b": "td03", "reason": "td01关于软件工具，td03关于体育赛事，不同页面类型"},
    {"a": "td04", "b": "td06", "reason": "td04关于游戏发行日期，td06关于电视节目集数，不同类型不同事项"},
    {"a": "td07", "b": "tp06", "reason": "td07要求编程语言含安装指南和语法说明，tp06要求Python含安装指南和语法示例，两者都要求做（同为must），内容有交集但不矛盾，需同时满足"},
    {"a": "td01", "b": "td02", "reason": "td01要求版本号+许可证，td02要求许可证，td02是td01子集——实际为冗余对，不在此列出"},
    {"a": "tp01", "b": "tp03", "reason": "tp01关于曹雪芹页面，tp03关于原神页面，不同具体页面"},
    {"a": "tp05", "b": "tp07", "reason": "tp05关于奥运会参赛国家，tp07关于游戏发行日期，完全不同主题"},
    {"a": "td03", "b": "tp05", "reason": "td03要求体育赛事含比赛日期场地，tp05要求奥运会含参赛国家，同主题不同事项，需同时满足"},
    {"a": "tg04", "b": "td01", "reason": "tg04关于外部链接格式，td01关于软件工具版本许可证，不同维度"},
]

# 修正兼容对样本（移除错误的条目）
compatible_pairs = [
    {"a": "tg01", "b": "tg04", "reason": "tg01关于导航栏，tg04关于外部链接格式，不同方面"},
    {"a": "tg02", "b": "tg03", "reason": "tg02要求分类标签，tg03要求导航栏链接，不同内容"},
    {"a": "td01", "b": "td03", "reason": "td01关于软件工具，td03关于体育赛事，不同页面类型"},
    {"a": "td04", "b": "td06", "reason": "td04关于游戏发行日期，td06关于电视节目集数，不同类型不同事项"},
    {"a": "td07", "b": "tp06", "reason": "td07要求编程语言含安装指南和语法说明，tp06要求Python含安装指南和语法示例，同为must，内容有交集但不矛盾，需同时满足"},
    {"a": "tp01", "b": "tp03", "reason": "tp01关于曹雪芹页面，tp03关于原神页面，不同具体页面"},
    {"a": "tp05", "b": "tp07", "reason": "tp05关于奥运会参赛国家，tp07关于游戏发行日期，完全不同主题"},
    {"a": "td03", "b": "tp05", "reason": "td03要求体育赛事含比赛日期场地，tp05要求奥运会含参赛国家，同主题不同事项，需同时满足"},
    {"a": "tg04", "b": "td01", "reason": "tg04关于外部链接格式，td01关于软件工具版本许可证，不同维度"},
    {"a": "td02", "b": "td04", "reason": "td02关于软件工具许可证，td04关于游戏发行日期，不同页面类型不同事项"},
]

# ============================================================
# 生成完整 ground truth
# ============================================================

id_to_content = {c["id"]: c["content"] for c in constraints}

gt_redundant = {frozenset({p["a"], p["b"]}) for p in redundant_pairs}
gt_conflict = {frozenset({p["a"], p["b"]}) for p in conflict_pairs}

all_pairs = list(combinations([c["id"] for c in constraints], 2))
labeled_fs = gt_redundant | gt_conflict
auto_compatible = [
    {"a": a, "b": b, "reason": "两条约束约束对象或要求维度不同，不构成冗余或冲突"}
    for a, b in all_pairs
    if frozenset({a, b}) not in labeled_fs
]

ground_truth = {
    "total_constraints": len(constraints),
    "total_pairs": len(all_pairs),
    "level_distribution": {
        "global": sum(1 for c in constraints if c["level"] == "global"),
        "domain": sum(1 for c in constraints if c["level"] == "domain"),
        "page": sum(1 for c in constraints if c["level"] == "page"),
    },
    "redundant_pairs": redundant_pairs,
    "conflict_pairs": conflict_pairs,
    "compatible_pairs_sample": compatible_pairs,
    "compatible_pairs_auto": auto_compatible,
    "summary": {
        "redundant": len(redundant_pairs),
        "conflict": len(conflict_pairs),
        "compatible": len(all_pairs) - len(redundant_pairs) - len(conflict_pairs),
    },
    "note": "此测试集为一次性生成，不可用于调参或发现问题。仅供 test_set_eval.py 运行一次使用。",
}

# ============================================================
# 保存
# ============================================================

with open("test_set_constraints.json", "w", encoding="utf-8") as f:
    json.dump(constraints, f, ensure_ascii=False, indent=2)

with open("test_set_ground_truth.json", "w", encoding="utf-8") as f:
    json.dump(ground_truth, f, ensure_ascii=False, indent=2)

print(f"测试集生成完成：{len(constraints)} 条约束")
print(f"  global: {ground_truth['level_distribution']['global']} 条")
print(f"  domain: {ground_truth['level_distribution']['domain']} 条")
print(f"  page:   {ground_truth['level_distribution']['page']} 条")
print(f"Ground Truth：")
print(f"  冗余对:   {ground_truth['summary']['redundant']} 对")
print(f"  冲突对:   {ground_truth['summary']['conflict']} 对")
print(f"  兼容对:   {ground_truth['summary']['compatible']} 对")
print(f"  总对数:   {ground_truth['total_pairs']} 对")
