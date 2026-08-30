"""
Wiki 编译下游任务定义
=====================
10 个任务，每个包含 raw document、page type、page name。

任务分布（按下游实验设计规范）：
  - 人物页：3 个  → 测试 Key Facts、来源、人物关系链接
  - 组织页：2 个  → 测试成立时间、总部、成员结构
  - 媒体页：2 个  → 测试作者、发布日期、例外条件
  - 产品页：2 个  → 测试版本、功能、相关项目、来源
  - 项目页：1 个  → 测试状态、负责人、里程碑
"""

# ============================================================
# 10 个 Wiki 编译任务
# ============================================================

WIKI_TASKS = [
    # --- 人物页 (1/3): John V ---
    {
        "task_id": "task01",
        "page_name": "John_V",
        "page_title": "John V",
        "domain_type": "人物",
        "page_tags": ["John V", "deceased", "已故", "Ernest I"],
        "raw_document": (
            "John V (1339-1379), Count of Armagnac from 1371 until his death. "
            "He was the son of Ernest I, Count of Armagnac. "
            "Born in 1339 in Lectoure, France. Died on May 16, 1379 in Auch. "
            "Nationality: French (Armagnac). "
            "Key facts: Succeeded his father Ernest I as Count; married Jeanne de Périgord; "
            "had children including John VI who succeeded him. "
            "Associated pages: Ernest I (father), John VI (son)."
        ),
    },
    # --- 人物页 (2/3): Marie Curie ---
    {
        "task_id": "task02",
        "page_name": "Marie_Curie",
        "page_title": "Marie Curie",
        "domain_type": "人物",
        "page_tags": ["Marie Curie", "deceased", "已故", "Pierre Curie"],
        "raw_document": (
            "Marie Skłodowska-Curie (1867-1934) was a Polish-French physicist and chemist. "
            "Born November 7, 1867 in Warsaw, Poland. Died July 4, 1934 in Passy, France. "
            "Nationality: Polish-French. "
            "Known for: Pioneering research on radioactivity; discovery of polonium and radium. "
            "She won the Nobel Prize in Physics in 1903 and in Chemistry in 1911. "
            "Married Pierre Curie in 1895; they collaborated on radioactivity research. "
            "Key facts: First woman to win a Nobel Prize; only person to win Nobel Prizes in two different scientific fields. "
            "Associated pages: Pierre Curie (husband), Henri Becquerel."
        ),
    },
    # --- 人物页 (3/3): Ada Lovelace ---
    {
        "task_id": "task03",
        "page_name": "Ada_Lovelace",
        "page_title": "Ada Lovelace",
        "domain_type": "人物",
        "page_tags": ["Ada Lovelace", "deceased", "已故", "Charles Babbage"],
        "raw_document": (
            "Ada Lovelace (1815-1852) was an English mathematician and writer. "
            "Born December 10, 1815 in London, England. Died November 27, 1852 in London. "
            "Nationality: British. "
            "Known for: Her work on Charles Babbage's early mechanical general-purpose computer, the Analytical Engine. "
            "She is credited with publishing the first algorithm intended to be processed by a machine, "
            "and is often regarded as the first computer programmer. "
            "Associated pages: Charles Babbage, Analytical Engine."
        ),
    },
    # --- 组织页 (1/2): TechCorp ---
    {
        "task_id": "task04",
        "page_name": "TechCorp",
        "page_title": "TechCorp",
        "domain_type": "组织",
        "page_tags": ["TechCorp", "组织"],
        "raw_document": (
            "TechCorp is a technology company founded in 2010. "
            "Headquarters: Shenzhen, China. "
            "Founded: March 15, 2010 by Zhang Wei. "
            "Main products: Cloud computing services, AI platform. "
            "Key members: Zhang Wei (CEO/Founder), Li Ming (CTO), Wang Fang (CFO). "
            "Organization structure: Engineering Division, Product Division, Operations Division. "
            "Revenue 2023: $5 billion. Employees: 12,000."
        ),
    },
    # --- 组织页 (2/2): World Health Organization ---
    {
        "task_id": "task05",
        "page_name": "WHO",
        "page_title": "World Health Organization",
        "domain_type": "组织",
        "page_tags": ["WHO", "World Health Organization", "组织"],
        "raw_document": (
            "The World Health Organization (WHO) is a specialized agency of the United Nations responsible for international public health. "
            "Founded: April 7, 1948. "
            "Headquarters: Geneva, Switzerland. "
            "Key members: Director-General Tedros Adhanom Ghebreyesus; Executive Board with 34 members. "
            "Organization structure: World Health Assembly (governing body), Executive Board, Secretariat with six regional offices. "
            "Mission: Attainment by all peoples of the highest possible level of health. "
            "Associated pages: United Nations, Geneva."
        ),
    },
    # --- 媒体页 (1/2): Inception (film) ---
    {
        "task_id": "task06",
        "page_name": "Inception",
        "page_title": "Inception",
        "domain_type": "媒体",
        "page_tags": ["电影", "Inception", "盗梦空间"],
        "raw_document": (
            "Inception (2010) is a science fiction action film directed by Christopher Nolan. "
            "Main cast: Leonardo DiCaprio (Cobb), Joseph Gordon-Levitt (Arthur), "
            "Elliot Page (Ariadne), Tom Hardy (Eames), Ken Watanabe (Saito). "
            "Release date: July 16, 2010. Director: Christopher Nolan. "
            "Production company: Legendary Pictures, Syncopy Inc. "
            "Not a documentary film. Key facts: Genre - Science Fiction/Action. "
            "Budget: $160 million. Box office: $836 million."
        ),
    },
    # --- 媒体页 (2/2): The Social Dilemma (documentary) ---
    {
        "task_id": "task07",
        "page_name": "The_Social_Dilemma",
        "page_title": "The Social Dilemma",
        "domain_type": "媒体",
        "page_tags": ["纪录片", "电影", "The Social Dilemma"],
        "raw_document": (
            "The Social Dilemma (2020) is a documentary film directed by Jeff Orlowski. "
            "Release date: January 26, 2020 (Sundance), September 9, 2020 (Netflix). "
            "Director: Jeff Orlowski. "
            "Featuring: Tristan Harris, Aza Raskin, Justin Rosenstein, Shoshana Zuboff, Jaron Lanier. "
            "Produced by: Larissa Rhodes. "
            "Distributed by: Netflix. "
            "Subject: The dangerous human impact of social networking, with tech experts sounding the alarm. "
            "This is a documentary film, so director information may be treated as an exception."
        ),
    },
    # --- 产品页 (1/2): Product A 3.0 ---
    {
        "task_id": "task08",
        "page_name": "Product_A_3_0",
        "page_title": "Product A 3.0",
        "domain_type": "产品",
        "page_tags": ["Product A 3.0", "产品"],
        "raw_document": (
            "Product A 3.0 is a data analytics platform released by TechCorp. "
            "Version: 3.0. Release date: June 15, 2024. "
            "Key features: Real-time dashboards, automated reporting, natural-language query, multi-source data integration. "
            "Related projects: Smart Report Project (built on Product A 3.0), Data Warehouse Migration. "
            "Dependencies: PostgreSQL 14, Redis 7, Kubernetes. "
            "Documentation source: docs.techcorp.com/product-a. "
            "Team: Data Platform Team."
        ),
    },
    # --- 产品页 (2/2): TensorFlow ---
    {
        "task_id": "task09",
        "page_name": "TensorFlow",
        "page_title": "TensorFlow",
        "domain_type": "产品",
        "page_tags": ["TensorFlow", "产品"],
        "raw_document": (
            "TensorFlow is an open-source machine learning framework developed by Google. "
            "Latest stable version: 2.17.0 (as of 2024). "
            "Key features: Deep learning model training and deployment, Keras integration, TensorFlow Lite for mobile/edge, "
            "TensorFlow.js for browser, distributed training with tf.distribute. "
            "Related projects: Keras, TensorFlow Extended (TFX), JAX. "
            "Dependencies: Python 3.9+, NumPy, CUDA (optional for GPU). "
            "Source repository: github.com/tensorflow/tensorflow. "
            "Maintainer: Google Brain Team and the TensorFlow team."
        ),
    },
    # --- 项目页 (1/1): Smart Report Project ---
    {
        "task_id": "task10",
        "page_name": "Smart_Report_Project",
        "page_title": "Smart Report Project",
        "domain_type": "项目",
        "page_tags": ["智能报表项目", "Smart Report Project", "项目"],
        "raw_document": (
            "The Smart Report Project is an internal initiative at TechCorp to build an automated business reporting system. "
            "Project status: In progress (Phase 2). "
            "Project owner: Li Ming (CTO). "
            "Key milestones: "
            "  - Q1 2024: Requirements gathering and architecture design; "
            "  - Q2 2024: MVP with 3 core report templates; "
            "  - Q3 2024: Integration with Product A 3.0 data pipeline; "
            "  - Q4 2024: Full rollout to all business units. "
            "Related products: Product A 3.0. "
            "Team members: Wang Fang (PM), Chen Jie (lead engineer), Liu Wei (data analyst)."
        ),
    },
]


def get_applicable_constraints(constraints, task):
    """
    根据任务信息筛选适用的约束。
    - global: 始终适用
    - domain: 约束文本中出现 "{domain_type}类型页面" 或 "{domain_type}页面" 短语时适用
    - page:   任务的 page_tags（排除泛化类型词）出现在约束文本中时适用

    历史缺陷：旧版用裸子串匹配（domain_type in content / tag in content），
    "项目" 类型任务会误匹配含"相关项目"字样的产品约束（d15/p14），
    "项目" 标签会误匹配含"相关项目链接"的 Product A 3.0 页面约束。
    """
    # 泛化类型词不能作为 page 级约束的匹配触发词
    # （具体实体/子类标签如 "Marie Curie"、"已故"、"电影" 仍可触发）
    GENERIC_TAGS = {"人物", "组织", "媒体", "产品", "项目"}

    applicable = []
    for c in constraints:
        if c["level"] == "global":
            applicable.append(c)
        elif c["level"] == "domain":
            dt = task.get("domain_type") or ""
            if dt and (f"{dt}类型页面" in c["content"] or f"{dt}页面" in c["content"]):
                applicable.append(c)
        elif c["level"] == "page":
            specific_tags = [t for t in task.get("page_tags", []) if t not in GENERIC_TAGS]
            if any(tag in c["content"] for tag in specific_tags):
                applicable.append(c)
    return applicable


# ============================================================
# Independent Gold Requirements（修复循环评价风险）
# ============================================================
# 实验审计 2 发现下游评价标准由 OURS 管线自输出决定，构成循环评价风险
# （如果 OURS 错漏了一条重要约束，该约束就不会进入检查标准，Ours 也不会失分）。
# 修复方案：每个任务的真实合理要求从 raw_document + domain_type + page_tags
# 独立列出，冻结为 gold_requirements.json，6 组统一使用此清单作为评价标准。

import os as _os
_GOLD_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                           "gold_requirements.json")


def _load_gold():
    if not _os.path.exists(_GOLD_PATH):
        raise FileNotFoundError(f"独立 Gold 文件不存在：{_GOLD_PATH}")
    import json as _json
    with open(_GOLD_PATH, encoding="utf-8") as _f:
        return _json.load(_f)


_GOLD_CACHE = None
def get_gold_data(force_reload=False):
    global _GOLD_CACHE
    if _GOLD_CACHE is None or force_reload:
        _GOLD_CACHE = _load_gold()
    return _GOLD_CACHE


def get_gold_requirements_for_task(task):
    """
    从 gold_requirements.json 取出该任务的独立约束清单。
    返回 schema 与 get_applicable_constraints 一致：
        [{'id': str, 'level': str, 'content': str}, ...]
    供 check_page / check_constraint 直接消费，无需任何上游管线输出。
    """
    data = get_gold_data()
    tid = task["task_id"]
    block = data.get(tid)
    if not block:
        raise KeyError(
            f"Gold 未定义任务 {tid} 的独立要求。请补 gold_requirements.json。"
        )
    return [
        {
            "id": r["id"],
            "level": r["level"],
            "content": r["text"],
            "_source": "independent_gold",
        }
        for r in block["requirements"]
    ]


if __name__ == "__main__":
    import json
    print(f"共 {len(WIKI_TASKS)} 个 Wiki 编译任务:\n")
    for t in WIKI_TASKS:
        tags = ", ".join(t["page_tags"]) or "(无)"
        print(f"  {t['task_id']}: {t['page_title']} | domain={t['domain_type']} | tags=[{tags}]")
        print(f"    raw: {t['raw_document'][:60]}...")
        print()
