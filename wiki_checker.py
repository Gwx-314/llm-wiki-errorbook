"""
统一 Wiki 页面 Checker
=====================
对编译后的 Wiki Markdown 页面执行约束检查。

策略：
  1. 简单格式规则 → 程序检查（正则/模式匹配）
  2. 需要语义理解的规则 → AI Judge（LLM 判定 + 输出 evidence）

程序检查覆盖的规则类型：
  - frontmatter 存在性及字段 (type/created/updated)
  - 双方括号 Wiki 链接 [[...]]
  - Related Pages / Related Sources 章节
  - 引用块摘要 (blockquote)
  - 表格表头
  - 标题与文件名一致性
  - 外部链接 URL 格式
  - 分类标签
  - 导航栏
  - Markdown 格式
  - 索引一致性（程序跳过，需上下文）
  - 概述章节

AI Judge 覆盖的规则类型：
  - 内容完整性（描述详细、不得省略关键细节）
  - 具体信息存在性（出生日期、导演、ISBN、坐标等）
  - 语义要求（按时间顺序、包含定义等）
  - 事实有来源引用支持
"""

import re
import json
import os

from llm_utils import HAS_API, call_llm, _load_dotenv, _cached_llm, LLM_MODEL, LLM_PROMPT_VERSION

_load_dotenv()


# ============================================================
# 程序检查函数
# ============================================================

def check_frontmatter(wiki_page, task=None):
    """检查 YAML frontmatter 是否存在"""
    pattern = r'^---\s*\n.*?\n---\s*\n?'
    if re.search(pattern, wiki_page, re.DOTALL):
        return True, "frontmatter", "Found YAML frontmatter block"
    return False, "frontmatter", "No frontmatter block found (expected ---...---)"


def check_frontmatter_field(wiki_page, field_name):
    """检查 frontmatter 中是否包含指定字段"""
    fm_match = re.search(r'^---\s*\n(.*?)\n---', wiki_page, re.DOTALL)
    if not fm_match:
        return False, f"frontmatter-{field_name}", f"No frontmatter found (cannot check {field_name} field)"
    fm_content = fm_match.group(1)
    if re.search(rf'^{field_name}\s*:', fm_content, re.MULTILINE):
        return True, f"frontmatter-{field_name}", f"Field '{field_name}' found in frontmatter"
    return False, f"frontmatter-{field_name}", f"Field '{field_name}' not found in frontmatter"


def check_wiki_links(wiki_page, task=None):
    """检查是否使用双方括号格式 Wiki 链接"""
    if re.search(r'\[\[.+\]\]', wiki_page):
        return True, "wiki-links", "Found double-bracket wiki links"
    return False, "wiki-links", "No [[...]] wiki links found"


def check_related_section(wiki_page, task=None, section_name="Related Pages"):
    """检查 Related Pages 或 Related Sources 章节"""
    pattern = rf'^#+\s*{re.escape(section_name)}'
    if re.search(pattern, wiki_page, re.MULTILINE | re.IGNORECASE):
        return True, f"section-{section_name.lower().replace(' ', '-')}", f"Found '{section_name}' section"
    return False, f"section-{section_name.lower().replace(' ', '-')}", f"No '{section_name}' section heading found"


def check_blockquote_summary(wiki_page, task=None):
    """检查是否有引用块摘要（blockquote）"""
    if re.search(r'^>\s+.+', wiki_page, re.MULTILINE):
        return True, "blockquote", "Found blockquote (summary)"
    return False, "blockquote", "No blockquote found (expected > summary text)"


def check_table_header(wiki_page, task=None):
    """检查表格是否包含表头行"""
    if re.search(r'\|.*?\|\n\|[\s-:]+\|', wiki_page):
        return True, "table-header", "Found table with header row"
    # No table is OK if constraint doesn't specifically require tables
    return None, "table-header", "No table found"


def check_title_filename(wiki_page, task):
    """检查标题与文件名是否一致"""
    h1_match = re.search(r'^#\s+(.+)', wiki_page, re.MULTILINE)
    if not h1_match:
        return False, "title-filename", "No H1 title found"
    title = h1_match.group(1).strip()
    page_name = task["page_name"]
    # Normalize: title should match page_name (allowing spaces vs underscores)
    title_normalized = title.replace(" ", "_").lower()
    page_name_normalized = page_name.lower()
    if title_normalized == page_name_normalized or page_name in title:
        return True, "title-filename", f"Title '{title}' matches filename '{page_name}'"
    return False, "title-filename", f"Title '{title}' does not match filename '{page_name}'"


def check_external_links(wiki_page, task=None):
    """检查外部链接是否使用完整 URL 格式"""
    # Find external links that are not in double brackets
    links = re.findall(r'\[([^\]]+)\]\(([^)]+)\)', wiki_page)  # [text](url)
    for text, url in links:
        if not url.startswith("http://") and not url.startswith("https://"):
            return False, "external-links", f"External link '{url}' is not a full URL"
    return True, "external-links", "All external links use full URL format"


def check_category_tags(wiki_page, task=None):
    """检查末尾是否有分类标签"""
    # Check for category-like tags at the end (## 分类, #tags, or [[Category:...]])
    patterns = [
        r'(?i)^#+\s*(分类|category|标签|tags)',
        r'\[\[category:',
        r'^tags:',
    ]
    for p in patterns:
        if re.search(p, wiki_page, re.MULTILINE):
            return True, "category-tags", "Found category tags section"
    return False, "category-tags", "No category tags section found at end of page"


def check_navigation_bar(wiki_page, task=None):
    """检查是否包含导航栏"""
    # Navigation bar could be a list of links at top, or a "导航" section
    patterns = [
        r'(?i)^#+\s*(导航|navigation)',
        r'(?i)导航栏',
        r'^\s*-\s*\[\[.+\]\].*\n\s*-\s*\[\[.+\]\]',  # list of wiki links (nav)
    ]
    for p in patterns:
        if re.search(p, wiki_page, re.MULTILINE):
            return True, "navigation-bar", "Found navigation bar"
    return False, "navigation-bar", "No navigation bar found"


def check_markdown_format(wiki_page, task=None):
    """检查是否使用 Markdown 格式编写"""
    has_heading = bool(re.search(r'^#+\s+', wiki_page, re.MULTILINE))
    has_content = len(wiki_page.strip()) > 50
    if has_heading and has_content:
        return True, "markdown-format", "Page uses Markdown format with headings"
    return False, "markdown-format", "Page does not appear to use Markdown format"


def check_overview_section(wiki_page, task=None):
    """检查是否包含概述章节"""
    patterns = [
        r'(?i)^#+\s*(概述|overview|简介|introduction)',
    ]
    for p in patterns:
        if re.search(p, wiki_page, re.MULTILINE):
            return True, "overview-section", "Found overview section"
    return False, "overview-section", "No overview section found"


def check_key_facts_section(wiki_page, task=None):
    """检查是否包含 Key Facts 章节"""
    patterns = [
        r'(?i)^#+\s*(key\s*facts|关键事实|关键信息)',
    ]
    for p in patterns:
        if re.search(p, wiki_page, re.MULTILINE):
            return True, "key-facts-section", "Found Key Facts section"
    return False, "key-facts-section", "No Key Facts section found"


# ============================================================
# 约束 → 检查方法映射
# ============================================================

def determine_check_method(constraint_text):
    """
    根据约束文本特征判断使用程序检查还是 AI Judge。
    返回 (check_fn, method_name) 或 (None, "ai-judge")
    """
    text = constraint_text.lower().replace(" ", "")

    # frontmatter + type/created/updated 字段
    if "frontmatter" in text:
        if "type" in text and ("字段" in text or "包含" in text):
            return lambda page, task: check_frontmatter_field(page, "type"), "programmatic"
        if "created" in text:
            return lambda page, task: check_frontmatter_field(page, "created"), "programmatic"
        if "updated" in text:
            return lambda page, task: check_frontmatter_field(page, "updated"), "programmatic"
        return check_frontmatter, "programmatic"

    # 双方括号 / wiki链接格式
    if "双方括号" in text or "[[" in constraint_text:
        return check_wiki_links, "programmatic"

    # Related Pages / Related Sources
    if "relatedpages" in text or "relatedsources" in text:
        section = "Related Pages" if "relatedpages" in text else "Related Sources"
        if "relatedpages" in text and "relatedsources" in text:
            def _check_both(page, task):
                r1 = check_related_section(page, task, "Related Pages")
                r2 = check_related_section(page, task, "Related Sources")
                if r1[0] and r2[0]:
                    return True, "section-related", "Both Related Pages and Sources found"
                return False, "section-related", f"Missing: {r1[2] if not r1[0] else r2[2]}"
            return _check_both, "programmatic"
        return lambda page, task: check_related_section(page, task, section), "programmatic"

    # 引用块摘要
    if "摘要" in text and "引用块" in text:
        return check_blockquote_summary, "programmatic"

    # 表格 + 表头
    if "表格" in text and "表头" in text:
        return check_table_header, "programmatic"

    # 标题 + 文件名
    if "标题" in text and "文件名" in text:
        return check_title_filename, "programmatic"

    # 外部链接 + URL
    if "外部链接" in text and "url" in text:
        return check_external_links, "programmatic"

    # 分类标签
    if "分类标签" in text:
        return check_category_tags, "programmatic"

    # 导航栏
    if "导航栏" in text:
        return check_navigation_bar, "programmatic"

    # Markdown 格式
    if "markdown" in text and "格式" in text:
        return check_markdown_format, "programmatic"

    # 概述章节
    if "概述" in text and "章节" in text:
        return check_overview_section, "programmatic"

    # Key Facts 章节
    if "keyfacts" in text:
        return check_key_facts_section, "programmatic"

    # 索引文件一致性 — 需要全局上下文，单个页面无法检查
    if "索引" in text and "index" in text:
        return None, "skip"  # 跳过（需要全局文件系统上下文）

    # 其余 → AI Judge
    return None, "ai-judge"


# ============================================================
# AI Judge
# ============================================================

def ai_judge(constraint, wiki_page):
    """
    用 LLM 判断 Wiki 页面是否满足约束。
    返回 (passed, method, evidence)
    """
    constraint_text = constraint["content"]

    if HAS_API:
        def _prompt_judge():
            return (
                "你是Wiki页面质量检查专家。判断以下Wiki页面是否满足给定的编辑约束。\n\n"
                f"约束规则：{constraint_text}\n\n"
                f"Wiki页面内容：\n```\n{wiki_page[:3000]}\n```\n\n"
                "判断该页面是否满足上述约束。\n"
                "输出格式（严格遵守）：\n"
                "RESULT: PASS 或 FAIL\n"
                "EVIDENCE: 如果FAIL，引用页面中缺失或违反约束的具体位置；如果PASS，说明页面中满足约束的部分。"
            )

        cache_key = f"judge|{constraint_text}|{wiki_page[:500]}"
        result = _cached_llm("wiki_judge", [constraint_text, wiki_page[:500]], _prompt_judge,
                            system_prompt="你是Wiki页面质量检查专家。", max_tokens=300)
        if result:
            passed = "PASS" in result.upper() and "FAIL" not in result.upper()
            # Extract evidence
            evidence = ""
            if "EVIDENCE:" in result.upper():
                idx = result.upper().index("EVIDENCE:")
                evidence = result[idx + 9:].strip()
            elif "EVIDENCE：" in result:
                idx = result.index("EVIDENCE：")
                evidence = result[idx + 9:].strip()
            else:
                evidence = result
            return passed, "ai-judge", evidence

    # 无 API 时，无法判定语义约束
    return None, "ai-judge", "No API available for semantic check"


# ============================================================
# 统一检查入口
# ============================================================

def check_constraint(constraint, wiki_page, task):
    """
    对单条约束执行检查。
    返回 dict: {
        "constraint_id": ...,
        "constraint_text": ...,
        "passed": True/False/None,
        "method": "programmatic" / "ai-judge" / "skip",
        "evidence": ...,
        "check_name": ...,
    }
    """
    check_fn, method = determine_check_method(constraint["content"])

    if method == "skip":
        return {
            "constraint_id": constraint.get("id", "?"),
            "constraint_text": constraint["content"],
            "passed": None,
            "method": "skip",
            "evidence": "Skipped: requires global context",
            "check_name": "skip",
        }

    if method == "programmatic" and check_fn:
        passed, check_name, evidence = check_fn(wiki_page, task)
    else:
        passed, check_name, evidence = ai_judge(constraint, wiki_page)

    return {
        "constraint_id": constraint.get("id", "?"),
        "constraint_text": constraint["content"],
        "passed": passed,
        "method": check_name if method == "programmatic" else "ai-judge",
        "evidence": evidence,
        "check_name": check_name,
    }


def check_page(wiki_page, applicable_constraints, task):
    """
    对一个 Wiki 页面执行所有适用约束的检查。
    返回 (results_list, n_pass, n_fail, n_skip, n_unevaluated)
    """
    results = []
    for c in applicable_constraints:
        result = check_constraint(c, wiki_page, task)
        results.append(result)

    n_pass = sum(1 for r in results if r["passed"] is True)
    n_fail = sum(1 for r in results if r["passed"] is False)
    n_skip = sum(1 for r in results if r["passed"] is None)
    n_total = len(results)

    return results, n_pass, n_fail, n_skip, n_total


if __name__ == "__main__":
    # 测试：用一个简单的 Wiki 页面检查约束
    test_page = """---
type: person
created: 2024-01-15
updated: 2024-08-20
---
# John V

> John V was Count of Armagnac from 1371 until his death in 1379.

## Key Facts
- Born: 1339
- Died: 1379
- Nationality: French

## Biography
John V was the son of [[Ernest I]].

## Related Pages
- [[Ernest I]]
"""

    test_constraints = [
        {"id": "g01", "level": "global", "content": "所有Wiki页面必须包含元数据frontmatter，包括type、created、updated字段"},
        {"id": "g04", "level": "global", "content": "Wiki链接必须使用双方括号格式，如[[page_name]]"},
        {"id": "g05", "level": "global", "content": "所有页面必须包含Related Pages和Related Sources章节"},
        {"id": "d01", "level": "domain", "content": "人物类型页面必须包含Key Facts章节，列出出生日期、国籍等关键事实"},
    ]

    task = {"page_name": "John_V", "page_title": "John V"}

    results, n_pass, n_fail, n_skip, n_total = check_page(test_page, test_constraints, task)
    print(f"Total: {n_total}, Pass: {n_pass}, Fail: {n_fail}, Skip: {n_skip}\n")
    for r in results:
        status = "PASS" if r["passed"] else ("SKIP" if r["passed"] is None else "FAIL")
        print(f"[{status}] {r['constraint_id']} ({r['method']})")
        print(f"  Evidence: {r['evidence'][:80]}")
        print()
