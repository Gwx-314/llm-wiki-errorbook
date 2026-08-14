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

# ============================================================
# API 配置（通过环境变量）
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
    key = f"{LLM_MODEL}|{kind}|" + "\u241e".join(sorted(key_parts))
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
                "判断以下两条Wiki编辑规则是否表达相同的约束要求（即是否冗余）。\n"
                "只需回答\"是\"或\"否\"。\n\n"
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
    策略：LLM > 相似度初筛 + 模态反向 + 话题重叠（含子串）
    """
    # 1. 优先用 LLM（带缓存）
    if HAS_API:
        def _prompt_conflict():
            return (
                "判断以下两条Wiki编辑规则是否存在语义冲突"
                "（一个要求做某事，另一个要求不做或可省略同一件事）。\n"
                "只需回答\"冲突\"或\"不冲突\"。\n\n"
                f"规则1：{text1}\n规则2：{text2}"
            )
        result = _cached_llm("conflict", [text1, text2], _prompt_conflict,
                             system_prompt="你是规则冲突检测专家。")
        if result is not None:
            return "冲突" in result and "不冲突" not in result

    # 2. 回退：相似度 + 模态反向 + 话题重叠
    embs = get_embeddings([text1, text2])
    sim = cosine_sim(embs[0], embs[1])

    if sim < 0.35:
        return False

    if not modal_conflict(text1, text2):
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
