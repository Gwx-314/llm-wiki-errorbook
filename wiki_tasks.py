"""
Wiki 编译下游任务定义
=====================
10 个任务，每个包含 raw document、page type、page name。
用于评估不同 Error Book 组别对 Wiki 页面编译质量的影响。

任务设计原则：
  - 覆盖训练集中的全部页面类型（人物/组织/事件/媒体/概念/地理/电影/书籍/战争/音乐/建筑）
  - 每个任务的 raw document 提供足够信息使 LLM 能满足约束
  - raw document 是半结构化文本，需要 LLM 编译为 Wiki Markdown
"""

# ============================================================
# 10 个 Wiki 编译任务
# ============================================================

WIKI_TASKS = [
    # --- Task 1: 人物页面（John V，已故） ---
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
    # --- Task 2: 电影页面（盗梦空间） ---
    {
        "task_id": "task02",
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
    # --- Task 3: 战争事件页面（第二次世界大战） ---
    {
        "task_id": "task03",
        "page_name": "World_War_II",
        "page_title": "World War II",
        "domain_type": "事件",
        "page_tags": ["战争", "战争事件", "World War II"],
        "raw_document": (
            "World War II (1939-1945) was a global war involving most of the world's nations. "
            "Start: September 1, 1939 (Germany invaded Poland). "
            "End: September 2, 1945 (Japan surrendered). "
            "Participants: Axis (Germany, Italy, Japan) vs Allies (USA, USSR, UK, China, France). "
            "Result: Allied victory. "
            "Key battles: Stalingrad (1942-1943), Normandy (1944), Midway (1942). "
            "Location: Europe, Pacific, Asia, Africa. "
            "Casualties: ~70-85 million."
        ),
    },
    # --- Task 4: 组织页面（某科技公司） ---
    {
        "task_id": "task04",
        "page_name": "TechCorp",
        "page_title": "TechCorp",
        "domain_type": "组织",
        "page_tags": ["组织", "TechCorp"],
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
    # --- Task 5: 概念页面（引力） ---
    {
        "task_id": "task05",
        "page_name": "Gravity",
        "page_title": "Gravity",
        "domain_type": "概念",
        "page_tags": ["概念", "Gravity", "引力"],
        "raw_document": (
            "Gravity is a fundamental interaction in physics, attracting masses. "
            "Definition: A force that attracts objects with mass toward each other. "
            "Classification: One of the four fundamental forces (with electromagnetism, strong, weak). "
            "Newton's law of universal gravitation: F = G(m1*m2)/r^2. "
            "Einstein's General Relativity: gravity as spacetime curvature. "
            "Key concepts: gravitational field, escape velocity, gravitational waves. "
            "Related: [[Theory of Relativity]], [[Newton's Laws]]."
        ),
    },
    # --- Task 6: 地理页面（北京） ---
    {
        "task_id": "task06",
        "page_name": "Beijing",
        "page_title": "Beijing",
        "domain_type": "地理",
        "page_tags": ["地理", "Beijing", "北京"],
        "raw_document": (
            "Beijing is the capital of China, located in northern China. "
            "Coordinates: 39.9042 N, 116.4074 E. "
            "Administrative division: Municipality directly under central government. "
            "Population: ~21.5 million (2023). Area: 16,410 km^2. "
            "Climate: Temperate continental monsoon. "
            "History: Capital of Jin, Yuan, Ming, Qing dynasties. "
            "Landmarks: Forbidden City, Great Wall, Temple of Heaven."
        ),
    },
    # --- Task 7: 书籍页面（红楼梦） ---
    {
        "task_id": "task07",
        "page_name": "Dream_of_the_Red_Chamber",
        "page_title": "Dream of the Red Chamber",
        "domain_type": None,  # 书籍 is not a domain type in training set
        "page_tags": ["书籍", "红楼梦", "Dream of the Red Chamber"],
        "raw_document": (
            "Dream of the Red Chamber (红楼梦) is a Chinese novel written by Cao Xueqin. "
            "ISBN: 978-7-02-00-1234-5. "
            "Publication: First published 1791 (120-chapter version). "
            "Publisher: People's Literature Publishing House. "
            "Author: Cao Xueqin (曹雪芹, ~1715-1763). "
            "Genre: Classical Chinese fiction. "
            "Related: [[Cao Xueqin]], [[Qing Dynasty Literature]]."
        ),
    },
    # --- Task 8: 音乐作品页面（命运交响曲） ---
    {
        "task_id": "task08",
        "page_name": "Symphony_No_5",
        "page_title": "Symphony No. 5",
        "domain_type": None,
        "page_tags": ["音乐", "音乐作品", "Symphony No. 5", "命运交响曲"],
        "raw_document": (
            "Symphony No. 5 in C minor, Op. 67 (命运交响曲) by Ludwig van Beethoven. "
            "Composer: Ludwig van Beethoven. "
            "Release/ premiere date: December 22, 1808 in Vienna. "
            "Duration: ~30-40 minutes, 4 movements. "
            "Key fact: Opening motif 'da-da-da-DUM' is one of the most famous in classical music. "
            "Related: [[Beethoven]], [[Classical Music]]."
        ),
    },
    # --- Task 9: 建筑页面（故宫） ---
    {
        "task_id": "task09",
        "page_name": "Forbidden_City",
        "page_title": "Forbidden City",
        "domain_type": None,
        "page_tags": ["建筑", "建筑类", "Forbidden City", "故宫"],
        "raw_document": (
            "The Forbidden City (故宫) is a palace complex in Beijing, China. "
            "Construction: Built 1406-1420 during the Ming Dynasty. "
            "Location: Central Beijing, 39.9163 N, 116.3972 E. "
            "Area: 720,000 m^2. Buildings: ~980. "
            "Builder: Yongle Emperor (Ming Dynasty). "
            "Function: Imperial palace for Ming and Qing dynasties (1420-1912). "
            "Related: [[Beijing]], [[Ming Dynasty]], [[Yongle Emperor]]."
        ),
    },
    # --- Task 10: 通用知识页面（无特定类型） ---
    {
        "task_id": "task10",
        "page_name": "Wiki_Editing_Guide",
        "page_title": "Wiki Editing Guide",
        "domain_type": None,
        "page_tags": [],
        "raw_document": (
            "This page provides guidelines for editing the wiki. "
            "All pages should follow consistent formatting. "
            "Created: 2024-01-15. Last updated: 2024-08-20. "
            "Type: guide. "
            "Related pages: [[Markdown Syntax]], [[Wiki Templates]]. "
            "The guide covers page structure, formatting rules, and best practices."
        ),
    },
]


def get_applicable_constraints(constraints, task):
    """
    根据任务信息筛选适用的约束。
    - global: 始终适用
    - domain: 任务的 domain_type 与约束文本中的页面类型匹配时适用
    - page: 任务的 page_tags 与约束文本中的页面引用匹配时适用
    """
    applicable = []
    for c in constraints:
        if c["level"] == "global":
            applicable.append(c)
        elif c["level"] == "domain":
            if task["domain_type"] and task["domain_type"] in c["content"]:
                applicable.append(c)
        elif c["level"] == "page":
            # 检查约束文本是否提及任务的页面标签
            if any(tag in c["content"] for tag in task["page_tags"]):
                applicable.append(c)
    return applicable


if __name__ == "__main__":
    import json
    print(f"共 {len(WIKI_TASKS)} 个 Wiki 编译任务:\n")
    for t in WIKI_TASKS:
        tags = ", ".join(t["page_tags"]) or "(无)"
        print(f"  {t['task_id']}: {t['page_title']} | domain={t['domain_type']} | tags=[{tags}]")
        print(f"    raw: {t['raw_document'][:60]}...")
        print()
