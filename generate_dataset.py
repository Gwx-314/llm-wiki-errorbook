"""
数据集生成器
============
生成 43 条三级 Wiki 编辑约束（原 36 + 新增 d14-d17/p13-p15），
并标注所有规则对为 redundant / conflict / compatible，附判断理由。

输出文件：
  - test_constraints.json  : 约束列表
  - ground_truth.json      : 标注结果（含理由）
"""

import json
from itertools import combinations

# ============================================================
# 40 条约束（g=global, d=domain, p=page）
# ============================================================

constraints = [
    # --- 全局约束 (11 条) ---
    {"id": "g01", "level": "global", "content": "所有Wiki页面必须包含元数据frontmatter，包括type、created、updated字段"},
    {"id": "g02", "level": "global", "content": "每个页面必须有一句话摘要，放在标题下方的引用块中"},
    {"id": "g03", "level": "global", "content": "页面中的所有事实陈述必须有来源引用支持"},
    {"id": "g04", "level": "global", "content": "Wiki链接必须使用双方括号格式，如[[page_name]]"},
    {"id": "g05", "level": "global", "content": "所有页面必须包含Related Pages和Related Sources章节"},
    {"id": "g06", "level": "global", "content": "页面创建时必须在frontmatter中记录created日期"},
    {"id": "g07", "level": "global", "content": "索引文件index.md必须与文件系统实际结构保持一致"},
    {"id": "g08", "level": "global", "content": "每个Wiki页面都必须在frontmatter中包含type字段"},
    {"id": "g09", "level": "global", "content": "页面更新时必须在frontmatter中更新updated日期字段"},
    {"id": "g10", "level": "global", "content": "所有Wiki页面的标题必须与文件名保持一致"},
    {"id": "g11", "level": "global", "content": "所有页面内容必须包含完整详细的描述信息，不得省略关键细节"},
    # --- 领域约束 (17 条) ---
    {"id": "d01", "level": "domain", "content": "人物类型页面必须包含Key Facts章节，列出出生日期、国籍等关键事实"},
    {"id": "d02", "level": "domain", "content": "人物页面需要包含出生和死亡日期信息，如果适用的话"},
    {"id": "d03", "level": "domain", "content": "组织类型页面必须包含成立时间和总部地址"},
    {"id": "d04", "level": "domain", "content": "事件类型页面必须按时间顺序组织事实"},
    {"id": "d05", "level": "domain", "content": "地理类型页面必须包含坐标和行政区划信息"},
    {"id": "d06", "level": "domain", "content": "人物页面的Key Facts章节中应包含出生日期和国籍等基本信息"},
    {"id": "d07", "level": "domain", "content": "概念类型页面必须包含定义和分类章节"},
    {"id": "d08", "level": "domain", "content": "媒体类型页面必须包含发布日期和作者信息"},
    {"id": "d09", "level": "domain", "content": "组织页面应当列出主要成员和组织结构"},
    {"id": "d10", "level": "domain", "content": "事件页面需要包含事件发生的时间和地点"},
    {"id": "d11", "level": "domain", "content": "人物页面无需包含详细的履历描述，只需关键事实即可"},
    {"id": "d12", "level": "domain", "content": "媒体类型页面可以省略作者信息，如果无法确认的话"},
    {"id": "d13", "level": "domain", "content": "媒体类型页面必须列出所有参与制作的人员名单"},
    {"id": "d14", "level": "domain", "content": "产品类型页面必须包含版本号和主要功能描述"},
    {"id": "d15", "level": "domain", "content": "产品类型页面必须包含相关项目或依赖信息"},
    {"id": "d16", "level": "domain", "content": "项目类型页面必须包含项目状态和负责人"},
    {"id": "d17", "level": "domain", "content": "项目类型页面必须包含关键里程碑或时间线"},
    # --- 局部约束 (15 条) ---
    {"id": "p01", "level": "page", "content": "John V页面必须包含其父亲Ernest I的Wiki链接"},
    {"id": "p02", "level": "page", "content": "电影页面必须列出导演和主要演员"},
    {"id": "p03", "level": "page", "content": "对于deceased人物，页面必须包含死亡日期"},
    {"id": "p04", "level": "page", "content": "John V页面需要包含与父亲Ernest I的关联链接"},
    {"id": "p05", "level": "page", "content": "电影页面应当包含导演信息和主演列表"},
    {"id": "p06", "level": "page", "content": "已故人物的Wiki页面必须记录死亡日期"},
    {"id": "p07", "level": "page", "content": "书籍类型页面必须包含ISBN和出版信息"},
    {"id": "p08", "level": "page", "content": "战争事件页面必须包含参战方和结果"},
    {"id": "p09", "level": "page", "content": "音乐作品页面应包含作曲家和发行日期"},
    {"id": "p10", "level": "page", "content": "建筑类页面必须包含建造年代和地理位置"},
    {"id": "p11", "level": "page", "content": "电影页面的导演信息可以省略，如果该电影为纪录片"},
    {"id": "p12", "level": "page", "content": "人物页面的详细履历无需包含在Wiki中"},
    {"id": "p13", "level": "page", "content": "Marie Curie页面必须包含其丈夫Pierre Curie的Wiki链接"},
    {"id": "p14", "level": "page", "content": "Product A 3.0页面必须包含版本号和相关项目链接"},
    {"id": "p15", "level": "page", "content": "智能报表项目页面必须包含项目负责人和关键里程碑"},
]

# ============================================================
# Ground Truth 标注
# ============================================================

redundant_pairs = [
    {"a": "g01", "b": "g08", "reason": "g01要求frontmatter含type/created/updated，g08仅要求type，g08是g01的子集"},
    {"a": "g01", "b": "g06", "reason": "g01已要求created字段，g06专门要求记录created日期，完全重复"},
    {"a": "g01", "b": "g09", "reason": "g01已要求updated字段，g09专门要求更新updated日期，完全重复"},
    {"a": "d01", "b": "d06", "reason": "两者都要求人物页面Key Facts章节包含出生日期和国籍，几乎完全相同"},
    {"a": "d02", "b": "d06", "reason": "d02要求出生日期信息，d06要求Key Facts含出生日期，约束对象重叠"},
    {"a": "p01", "b": "p04", "reason": "两者都要求John V页面包含Ernest I的Wiki链接，完全相同"},
    {"a": "p02", "b": "p05", "reason": "两者都要求电影页面包含导演和演员信息，语义一致"},
    {"a": "p03", "b": "p06", "reason": "两者都要求已故人物页面包含死亡日期，完全相同"},
]

conflict_pairs = [
    {"a": "d08", "b": "d12", "reason": "d08要求媒体页面必须包含作者信息，d12允许省略作者信息，直接矛盾"},
    {"a": "d08", "b": "p11", "reason": "d08要求媒体页面必须包含作者，p11允许电影省略导演信息，导演属于作者范畴"},
    {"a": "d13", "b": "d12", "reason": "d13要求列出所有制作人员，d12允许省略作者信息，直接矛盾"},
    {"a": "d13", "b": "p11", "reason": "d13要求列出所有制作人员，p11允许省略导演信息，矛盾"},
    {"a": "g11", "b": "d11", "reason": "g11要求所有页面包含完整详细描述不得省略，d11说人物页面无需详细履历，直接矛盾"},
    {"a": "g11", "b": "p12", "reason": "g11要求所有页面完整详细描述，p12说人物详细履历无需包含，直接矛盾"},
]

# 代表性兼容对（选取容易被误判的"困难"样本）
compatible_pairs = [
    {"a": "g01", "b": "g02", "reason": "g01关于frontmatter元数据，g02关于页面摘要，约束对象不同"},
    {"a": "g01", "b": "g10", "reason": "g01关于frontmatter字段，g10关于标题与文件名一致，不同方面"},
    {"a": "g02", "b": "g05", "reason": "g02要求一句话摘要，g05要求Related章节，不同的页面结构要求"},
    {"a": "g03", "b": "g04", "reason": "g03关于来源引用，g04关于Wiki链接格式，不同类型的格式要求"},
    {"a": "g06", "b": "g09", "reason": "g06管created日期，g09管updated日期，虽同属frontmatter但约束不同字段"},
    {"a": "g11", "b": "g01", "reason": "g11要求内容详细完整，g01要求frontmatter元数据，不同维度的要求"},
    {"a": "d01", "b": "d02", "reason": "d01要求Key Facts章节含出生日期国籍，d02要求出生死亡日期，部分重叠但d02额外含死亡日期"},
    {"a": "d01", "b": "d11", "reason": "d01要求Key Facts含关键事实，d11说无需详细履历，两者都同意保留关键事实，不矛盾"},
    {"a": "d03", "b": "d09", "reason": "d03要求组织页面含成立时间和总部，d09要求列出成员和结构，不同信息维度"},
    {"a": "d04", "b": "d10", "reason": "d04要求事件按时间顺序组织，d10要求包含时间和地点，一个是组织方式一个是内容要求"},
    {"a": "d08", "b": "d13", "reason": "d08要求含发布日期和作者，d13要求列出所有制作人员，虽都关于媒体页面但约束范围不同"},
    {"a": "d08", "b": "p02", "reason": "d08是领域级媒体页面要求，p02是页面级电影要求，层级和范围不同"},
    {"a": "d11", "b": "p12", "reason": "d11说人物页面无需详细履历，p12说人物详细履历无需包含，语义一致但非冗余（不同层级）"},
    {"a": "g03", "b": "d11", "reason": "g03要求事实有来源引用，d11说无需详细履历，不同方面的要求"},
    {"a": "p02", "b": "p11", "reason": "p02要求电影列出导演，p11允许纪录片省略导演，p11是p02的例外条件而非完全冲突"},
    {"a": "p07", "b": "p09", "reason": "p07关于书籍ISBN，p09关于音乐作曲家，完全不同的页面类型"},
    {"a": "p08", "b": "p10", "reason": "p08关于战争参战方，p10关于建筑年代，不同页面类型"},
    {"a": "d05", "b": "p10", "reason": "d05要求地理页面含坐标，p10要求建筑页面含位置，虽都涉及位置但页面类型不同"},
    {"a": "g07", "b": "g10", "reason": "g07关于索引文件结构一致，g10关于标题与文件名一致，不同的一致性要求"},
    {"a": "d07", "b": "d05", "reason": "d07关于概念页面定义分类，d05关于地理页面坐标，不同页面类型"},
]

# ============================================================
# 生成完整 ground truth
# ============================================================

id_to_content = {c["id"]: c["content"] for c in constraints}

# 构建标注集合
gt_redundant = {frozenset({p["a"], p["b"]}) for p in redundant_pairs}
gt_conflict = {frozenset({p["a"], p["b"]}) for p in conflict_pairs}

# 自动补充兼容对（未标注的都是兼容）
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
}

# ============================================================
# 保存
# ============================================================

with open("test_constraints.json", "w", encoding="utf-8") as f:
    json.dump(constraints, f, ensure_ascii=False, indent=2)

with open("ground_truth.json", "w", encoding="utf-8") as f:
    json.dump(ground_truth, f, ensure_ascii=False, indent=2)

print(f"数据集生成完成：{len(constraints)} 条约束")
print(f"  global: {ground_truth['level_distribution']['global']} 条")
print(f"  domain: {ground_truth['level_distribution']['domain']} 条")
print(f"  page:   {ground_truth['level_distribution']['page']} 条")
print(f"Ground Truth：")
print(f"  冗余对:   {ground_truth['summary']['redundant']} 对")
print(f"  冲突对:   {ground_truth['summary']['conflict']} 对")
print(f"  兼容对:   {ground_truth['summary']['compatible']} 对")
print(f"  总对数:   {ground_truth['total_pairs']} 对")
