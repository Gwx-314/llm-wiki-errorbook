"""
LLM 工具模块
============
支持 OpenAI 兼容 API 调用；无 API 时使用 bge + 启发式智能回退。

功能：
  - check_redundant(text1, text2)  : 判断两条约束是否冗余
  - check_conflict(text1, text2)   : 判断两条约束是否冲突
  - merge_texts(texts)             : 合并多条约束为一条
  - classify_level(text, examples) : 新规则自动分层
"""

import os
import json
import numpy as np


def _load_dotenv(path=".env"):
    """轻量 .env 加载器：KEY=VALUE 格式，忽略 # 注释，不覆盖已存在的环境变量"""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv()

# ============================================================
# API 配置（通过环境变量，也可写入 .env）
# ============================================================

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
HAS_API = bool(LLM_API_KEY)

if HAS_API:
    try:
        from openai import OpenAI
        _client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        print(f"[LLM] 使用 API: {LLM_MODEL} @ {LLM_BASE_URL}")
    except ImportError:
        print("[LLM] openai 库未安装，将使用回退模式")
        HAS_API = False
        _client = None
else:
    _client = None
    print("[LLM] 未配置 API，使用 bge + 启发式回退")

# ============================================================
# bge 模型（延迟加载）
# ============================================================

_bge_model = None

def get_bge_model():
    global _bge_model
    if _bge_model is None:
        from sentence_transformers import SentenceTransformer
        candidates = [
            "./models/models/BAAI--bge-small-zh-v1.5/snapshots/master",
            "BAAI/bge-small-zh-v1.5",
        ]
        for path in candidates:
            try:
                _bge_model = SentenceTransformer(path)
                _bge_model.encode(["test"], show_progress_bar=False)
                print(f"[bge] 加载自: {path}")
                break
            except Exception:
                continue
        if _bge_model is None:
            raise RuntimeError("无法加载 bge 模型")
    return _bge_model


def get_embeddings(texts):
    """批量获取 bge 嵌入向量"""
    return get_bge_model().encode(texts, show_progress_bar=False)


def cosine_sim(a, b):
    """余弦相似度"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ============================================================
# LLM 判定缓存（避免重复调用，重跑实验零消耗）
# ============================================================

LLM_CACHE_FILE = os.environ.get("LLM_CACHE_FILE", ".llm_cache.json")
# prompt 版本号：修改判定 prompt 后递增，强制旧缓存键失效
LLM_PROMPT_VERSION = "v6-exempt2"
_llm_cache = {}
_cache_loaded = False


def _load_llm_cache():
    """加载缓存文件到内存（只加载一次）"""
    global _cache_loaded
    if _cache_loaded:
        return
    _cache_loaded = True
    if os.path.exists(LLM_CACHE_FILE):
        try:
            with open(LLM_CACHE_FILE, "r", encoding="utf-8") as f:
                _llm_cache.update(json.load(f))
            print(f"[LLM] 已加载判定缓存 {len(_llm_cache)} 条")
        except Exception:
            pass


def _save_llm_cache():
    """把内存缓存写回文件"""
    try:
        with open(LLM_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_llm_cache, f, ensure_ascii=False, indent=1)
    except Exception as e:
        print(f"[LLM] 缓存写入失败: {e}")


def _cached_llm(kind, key_parts, prompt_builder,
                system_prompt=None, temperature=0.0, max_tokens=100):
    """
    带缓存的 LLM 调用。
    - kind: 判定类型（redundant/conflict/merge/level）
    - key_parts: 用于构造缓存键的文本序列（规则对等，顺序无关）
    - prompt_builder: 生成 prompt 的闭包（命中缓存时不执行）
    命中缓存直接返回历史结果；未命中则调用 LLM 并落盘。
    """
    if not HAS_API:
        return None
    _load_llm_cache()
    # 缓存键带 prompt 版本号：调整 prompt 后旧判定自动失效（无需手动删缓存）
    key = f"{LLM_MODEL}|{LLM_PROMPT_VERSION}|{kind}|" + "\u241e".join(sorted(key_parts))
    if key in _llm_cache:
        return _llm_cache[key]
    result = call_llm(prompt_builder(), system_prompt=system_prompt,
                      temperature=temperature, max_tokens=max_tokens)
    if result is not None:
        _llm_cache[key] = result
        _save_llm_cache()
    return result


# ============================================================
# LLM 调用
# ============================================================

def call_llm(prompt, system_prompt=None, temperature=0.0, max_tokens=100):
    """调用大模型，无 API 时返回 None"""
    if not HAS_API:
        return None
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    try:
        resp = _client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[LLM] API 调用失败: {e}")
        return None


# ============================================================
# 启发式回退：关键词与模态词
# ============================================================

import jieba

MUST_WORDS = ["必须", "需要", "应当", "应该", "务必", "须", "应包含", "应列出", "应记录"]
NO_NEED_WORDS = ["无需", "可以不", "省略", "不必", "可选", "可以省", "可以忽略", "不强制"]
# "不得省略" 是加强要求（=必须包含），不是"允许省略"，用于排除否定形式
NEGATED_NO_NEED = ["不得省略", "不能省略", "不可省略", "不要省略", "不允许省略"]

# 领域强词：同时共享 ≥2 个即高度可能为冗余（frontmatter 类模板字段）
STRONG_WORDS = {
    "frontmatter", "created", "updated", "type", "isbn",
    "section", "related", "pages", "sources", "index",
}

_STOPWORDS = {
    "必须", "需要", "应当", "应该", "无需", "可以", "省略", "不必", "可选",
    "页面", "所有", "每个", "包含", "如果", "的话",
    "以及", "或者", "即可", "列出", "记录", "保持", "一致",
    "支持", "使用", "放在", "位于", "其中",
    # 高频泛词（不是话题词）
    "人物", "类型", "事实", "关键", "信息", "内容",
    # 说明："信息/内容" 是高频通用词（大量约束含"信息"），进停用词避免误报；
    #       "详细" 保留用于子串重叠判断（如"详细履历" ⊃ "详细"）
    "wiki", "的", "在", "中", "为", "是", "有", "与", "及", "等", "和", "或", "如果适用",
    # 说明：frontmatter/created/updated/type/isbn 等"领域强词"刻意不进停用词，
    #       它们是判断冗余/冲突的关键话题词（见 STRONG_WORDS）
}


def extract_keywords(text):
    """用 jieba 分词提取话题关键词"""
    words = jieba.cut(text)
    result = set()
    for w in words:
        w = w.strip().lower()
        if len(w) >= 2 and w not in _STOPWORDS:
            if any(c.isalpha() or "\u4e00" <= c <= "\u9fff" for c in w):
                result.add(w)
    return result


# ============================================================
# 模态信号与话题重叠
# ============================================================

def modal_signal(text):
    """
    判断一条约束的模态方向。
    返回 "must"（要求做）/ "no"（允许省略不做）/ None（无明显模态）。
    处理否定形式："不得省略" 是加强要求（=must），不是 no。
    """
    has_negated_no = any(w in text for w in NEGATED_NO_NEED)
    has_must = any(w in text for w in MUST_WORDS) or has_negated_no
    has_no = any(w in text for w in NO_NEED_WORDS) and not has_negated_no
    if has_must and has_no:
        return "must"   # "必须包含，不得省略" → 整体是要求
    if has_no:
        return "no"
    if has_must:
        return "must"
    return None


def modal_conflict(t1, t2):
    """两条约束模态反向（一个要求、一个允许省略）→ 冲突候选"""
    s1, s2 = modal_signal(t1), modal_signal(t2)
    return (s1 == "must" and s2 == "no") or (s1 == "no" and s2 == "must")


def has_overlap(kw1, kw2):
    """话题重叠（含子串匹配，应对 jieba 切词粒度不一致）"""
    for a in kw1:
        for b in kw2:
            if a == b or a in b or b in a:
                return True
    return False


# ============================================================
# 核心功能函数
# ============================================================

def check_redundant(text1, text2, sim_threshold=0.65):
    """
    判断两条约束是否冗余（表达相同的约束要求）。
    策略：LLM > 模态反向排除 > 高相似度 > 领域强词共享 > 相似度+话题重叠

    判定规则（回退模式）：
      1. 模态反向（一个必须、一个允许省略）→ 不是冗余（是冲突候选）
      2. 双双"允许省略"（同为 no）→ 不算冗余（软约束可分层共存）
      3. 相似度 ≥ 0.85 → 冗余
      4. 共享领域强词 ≥ 2 个（如 frontmatter+created）→ 冗余
      5. 相似度 ≥ sim_threshold 且话题重叠率 ≥ 0.6 → 冗余
    """
    # 1. 优先用 LLM（带缓存：同一规则对只判断一次）
    if HAS_API:
        def _prompt_redundant():
            return (
                "你是Wiki编辑规则冗余检测专家。判断两条规则是否表达同一约束要求，"
                "满足以下任一条件即为冗余：\n"
                "1) 核心约束相同，仅措辞/同义表达不同"
                "（如\"必须列出导演和主要演员\"与\"应当包含导演信息和主演列表\"、"
                "\"包含Wiki链接\"与\"包含关联链接\"，都是同一要求）；\n"
                "2) 一条是另一条的子集"
                "（如\"必须包含type、created、updated字段\"覆盖\"必须包含type字段\"）。\n\n"
                "不算冗余的情况：\n"
                "- 要求的内容不同（即使话题相近，如frontmatter与引用来源，两条规则需同时满足）；\n"
                "- 约束对象不同（如通用人物页面 vs 已故人物子类）；\n"
                "- 一条要求做X、另一条允许省略X（这是冲突候选，不是冗余）。\n\n"
                "示例：\n"
                "规则1：所有Wiki页面必须包含元数据frontmatter，包括type、created、updated字段。\n"
                "规则2：每个Wiki页面都必须在frontmatter中包含type字段。\n"
                "→ 是（规则2是规则1的子集）\n\n"
                "规则1：电影页面必须列出导演和主要演员。\n"
                "规则2：电影页面应当包含导演信息和主演列表。\n"
                "→ 是（同义改写，同一要求）\n\n"
                "规则1：所有Wiki页面必须包含元数据frontmatter。\n"
                "规则2：所有页面必须包含Related Pages章节。\n"
                "→ 否（要求不同的内容，需同时满足）\n\n"
                "规则1：人物页面需要包含出生和死亡日期。\n"
                "规则2：对于deceased人物，页面必须包含死亡日期。\n"
                "→ 否（约束对象不同：通用人物 vs 已故人物子类）\n\n"
                f"现在判断以下两条规则是否冗余，只回答\"是\"或\"否\"：\n"
                f"规则1：{text1}\n规则2：{text2}"
            )
        result = _cached_llm("redundant", [text1, text2], _prompt_redundant,
                             system_prompt="你是规则分析专家。")
        if result is not None:
            return "是" in result and "否" not in result

    # 2. 回退：bge 语义相似度 + 启发式规则
    embs = get_embeddings([text1, text2])
    sim = cosine_sim(embs[0], embs[1])

    s1, s2 = modal_signal(text1), modal_signal(text2)
    # 模态反向 → 冲突，不是冗余
    if (s1 == "must" and s2 == "no") or (s1 == "no" and s2 == "must"):
        return False
    # 两条都是"允许省略"的软约束 → 分层可共存，不合并
    if s1 == "no" and s2 == "no":
        return False

    if sim >= 0.85:
        return True

    kw1 = extract_keywords(text1)
    kw2 = extract_keywords(text2)

    # 子类限定词排除：一方约束对象是子类（已故/deceased人物），另一方是通用类
    # （通用"人物页面需要出生死亡日期" vs 子类"已故人物必须记录死亡日期"——对象不同，非冗余）
    SUBCLASS_WORDS = {"已故", "deceased", "去世"}
    if (kw1 & SUBCLASS_WORDS) and not (kw2 & SUBCLASS_WORDS):
        return False
    if (kw2 & SUBCLASS_WORDS) and not (kw1 & SUBCLASS_WORDS):
        return False

    # 共享领域强词 ≥ 2（frontmatter 类模板字段）→ 几乎必为冗余
    strong_shared = len(kw1 & kw2 & STRONG_WORDS)
    if strong_shared >= 2:
        return True

    if sim >= sim_threshold and kw1 and kw2:
        overlap_ratio = len(kw1 & kw2) / min(len(kw1), len(kw2))
        if overlap_ratio >= 0.6:
            return True

    return False


def check_conflict(text1, text2):
    """
    判断两条约束是否冲突。
    融合架构：模态反向（一条必须、一条允许省略）是冲突的必要条件（保证精度），
    LLM 语义确认（能识别上下位词如"制作人员⊇导演"）或话题重叠提供召回。
    无 API 时回退为 模态反向 + 话题重叠。
    """
    # 0. 模态反向是必要条件：无反向 → 无论 LLM/相似度如何都不构成冲突
    if not modal_conflict(text1, text2):
        return False

    # 1. LLM 语义确认（带缓存）
    if HAS_API:
        def _prompt_conflict():
            return (
                "你是Wiki编辑规则冲突检测专家。判断两条规则是否矛盾，"
                "同时满足以下两条即为冲突：\n"
                "1) 针对同一个约束对象（同一类页面/同一事项）；\n"
                "2) 一条规则要求必须做X（必须/需要/应当…），"
                "另一条规则允许省略X或禁止X（无需/可省略/不必…）。\n\n"
                "注意：\n"
                "- 约束对象指\"约束的事项内容\"，不只是页面类型："
                "\"必须包含摘要\"与\"导演信息可省略\"针对不同事项，不冲突；"
                "而\"必须包含作者信息\"与\"导演信息可省略\"同属媒体内容的人员信息，冲突；\n"
                "- 豁免型规则（如\"X可以省略\"）只豁免其指定的内容，"
                "不影响对其他内容的必须要求；\n"
                "- 有条件的豁免（如\"如果该电影为纪录片\"可省略）不化解矛盾；\n"
                "- 子类页面（如电影页面）属于其父类页面（如媒体页面），"
                "父类与子类的规则约束同一对象。\n\n"
                "不算冲突的情况：\n"
                "- 两条规则要求的内容不同（即使都属于同一页面，需同时满足）；\n"
                "- 一条是另一条更具体/更细化的版本；\n"
                "- 约束对象不同（如通用人物 vs 已故人物子类）。\n\n"
                "示例：\n"
                "规则1：媒体类型页面必须包含作者信息。\n"
                "规则2：媒体类型页面允许省略作者信息。\n"
                "→ 冲突（同一对象、模态反向）\n\n"
                "规则1：媒体类型页面必须包含作者信息。\n"
                "规则2：电影页面可省略导演信息，如果该电影为纪录片。\n"
                "→ 冲突（电影属于媒体；作者信息与导演信息同属媒体人员信息，同一事项）\n\n"
                "规则1：每个页面必须有一句话摘要，放在标题下方的引用块中。\n"
                "规则2：电影页面的导演信息可以省略，如果该电影为纪录片。\n"
                "→ 不冲突（摘要与导演信息是不同内容，需同时满足）\n\n"
                "规则1：所有页面内容必须包含完整详细的描述信息，不得省略关键细节。\n"
                "规则2：媒体类型页面可以省略作者信息，如果无法确认的话。\n"
                "→ 不冲突（作者信息不属于描述性的关键细节，两条规则针对不同内容）\n\n"
                "规则1：人物页面无需包含详细的履历描述，只需关键事实即可。\n"
                "规则2：媒体类型页面必须列出所有参与制作的人员名单。\n"
                "→ 不冲突（人物页面与媒体类型页面是不同类型的页面，约束对象不同）\n\n"
                "规则1：所有页面内容必须包含完整详细的描述信息，不得省略关键细节。\n"
                "规则2：人物页面的详细履历无需包含在Wiki中。\n"
                "→ 冲突（一条要求完整描述，一条允许省略描述性内容）\n\n"
                "规则1：所有页面必须包含元数据frontmatter。\n"
                "规则2：页面中的所有事实陈述必须有来源引用支持。\n"
                "→ 不冲突（要求不同的内容，需同时满足）\n\n"
                "规则1：人物页面必须包含出生日期。\n"
                "规则2：已故人物页面必须包含死亡日期。\n"
                "→ 不冲突（约束对象不同）\n\n"
                f"现在判断以下两条规则是否冲突，只回答\"冲突\"或\"不冲突\"：\n"
                f"规则1：{text1}\n规则2：{text2}"
            )
        result = _cached_llm("conflict", [text1, text2], _prompt_conflict,
                             system_prompt="你是规则冲突检测专家。")
        if result is not None:
            if "冲突" in result and "不冲突" not in result:
                return True
            # LLM 判"不冲突"：回退到话题重叠（保留原启发式召回）

    # 2. 回退：话题重叠（含子串）
    embs = get_embeddings([text1, text2])
    sim = cosine_sim(embs[0], embs[1])
    if sim < 0.35:
        return False
    kw1 = extract_keywords(text1)
    kw2 = extract_keywords(text2)
    return has_overlap(kw1, kw2)


def check_relation(text1, text2):
    """
    判断两条约束的关系：redundant / conflict / compatible
    """
    if check_redundant(text1, text2):
        return "redundant"
    if check_conflict(text1, text2):
        return "conflict"
    return "compatible"


def merge_texts(texts):
    """
    合并多条约束为一条。
    LLM > 取最长最完整的
    """
    if len(texts) == 1:
        return texts[0]

    if HAS_API:
        combined = "\n".join(f"规则{i+1}：{t}" for i, t in enumerate(texts))
        def _prompt_merge():
            return (
                "将以下多条Wiki编辑规则合并为一条最完整、最准确的规则，"
                "保留所有关键信息，去除重复内容：\n\n"
                f"{combined}\n\n只输出合并后的规则文本。"
            )
        result = _cached_llm("merge", texts, _prompt_merge,
                             system_prompt="你是规则合并专家。", max_tokens=300)
        if result:
            return result

    return max(texts, key=len)


def merge_conflict_pair(high_text, low_text, high_level="global", low_level="page"):
    """
    冲突消解 v2：把一对冲突约束（"必须X" vs "满足条件可省略X"）合并为一条，
    而非删除低优先级——保留强制要求主体，把低优先级的适用条件改写为例外子句。
    LLM 合并 > 分号拼接回退（拼接同样无损，只是不如 LLM 通顺）。
    """
    if not low_text:
        return high_text

    if HAS_API:
        def _prompt_cmerge():
            return (
                "以下两条Wiki编辑规则存在冲突（一条强制要求，另一条允许省略/可选）：\n"
                f"规则A（{high_level}层级，优先级高）：{high_text}\n"
                f"规则B（{low_level}层级，优先级低）：{low_text}\n\n"
                "请合并为一条规则：以规则A的强制要求为主体，"
                "把规则B的适用条件改写为规则A的例外子句"
                '（句式如"必须X；若…则可省略X"）。'
                "不得丢失任何一方的适用条件，只输出合并后的规则文本。"
            )
        result = _cached_llm("conflict_merge", [high_text, low_text], _prompt_cmerge,
                             system_prompt="你是规则冲突消解专家。", max_tokens=300)
        if result:
            return result

    sep = "" if high_text.endswith(("；", ";")) else "；"
    return high_text + sep + low_text


def classify_level(text, examples):
    """
    将新规则分类为 global / domain / page。
    LLM > bge 相似度匹配
    """
    if HAS_API:
        example_text = "\n".join(
            f"[{ex['level']}] {ex['content']}" for ex in examples[:15]
        )
        def _prompt_level():
            return (
                "判断以下Wiki编辑规则属于哪个层级：\n"
                "- global：适用于所有页面的通用规则\n"
                "- domain：适用于特定类型页面（人物、组织、事件等）的规则\n"
                "- page：适用于特定具体页面的规则\n\n"
                f"参考示例：\n{example_text}\n\n"
                f"待分类规则：{text}\n\n只回答 global、domain 或 page。"
            )
        result = _cached_llm("level", [text], _prompt_level,
                             system_prompt="你是规则分类专家。")
        if result:
            r = result.strip().lower()
            if r in ("global", "domain", "page"):
                return r

    # 回退：bge 相似度匹配
    model = get_bge_model()
    text_emb = model.encode([text], show_progress_bar=False)[0]

    best_level = "global"
    best_sim = -1.0

    for level in ["global", "domain", "page"]:
        level_examples = [ex["content"] for ex in examples if ex["level"] == level]
        if level_examples:
            level_embs = model.encode(level_examples, show_progress_bar=False)
            sims = [cosine_sim(text_emb, e) for e in level_embs]
            avg_sim = float(np.mean(sims))
            if avg_sim > best_sim:
                best_sim = avg_sim
                best_level = level

    return best_level
