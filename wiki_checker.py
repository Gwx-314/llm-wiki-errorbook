"""
统一 Wiki 页面 Checker
=====================
对编译后的 Wiki Markdown 页面执行约束检查。

策略：
  1. 简单格式规则 → 程序检查（正则/模式匹配）
  2. 需要语义理解的规则 → AI Judge（LLM 判定 + 输出 evidence）

输出格式（与下游实验规范一致）：
  {
    "page_id": "...",
    "constraint_id": "...",
    "constraint": "...",
    "status": "ok" | "violated" | "skipped",
    "evidence": "...",
    "severity": "major" | "minor" | "info",
    "method": "programmatic" | "ai-judge" | "skip",
    "check_name": "..."
  }
"""

import re
import json
import hashlib
import os

from llm_utils import HAS_API, call_llm, _load_dotenv, _cached_llm, LLM_MODEL, LLM_PROMPT_VERSION

_load_dotenv()


# ============================================================
# severity 推断
# ============================================================

def infer_severity(constraint_text):
    """
    根据约束模态词推断严重程度：
      - major: 必须 / 所有...必须 / 务必 / 不得省略
      - info:  可以 / 可省略 / 无需 / 不需要 / 可选（例外/许可）
      - minor: 应当 / 需要 / 应 / 默认
    """
    t = constraint_text
    if "不得省略" in t or "不能省略" in t or "不可省略" in t:
        return "major"
    if "必须" in t or "务必" in t:
        return "major"
    if any(w in t for w in ["可以", "可省略", "无需", "不需要", "可选", "可以省"]):
        return "info"
    if any(w in t for w in ["应当", "需要", "应该", "应包含", "应列出", "应记录", "必须"]):
        return "minor"
    return "minor"


# ============================================================
# 程序检查函数
# 返回 (passed_bool_or_None, check_name, evidence)
# ============================================================

def check_frontmatter(wiki_page, task=None):
    pattern = r'^---\s*\n.*?\n---\s*\n?'
    if re.search(pattern, wiki_page, re.DOTALL):
        return True, "frontmatter", "Found YAML frontmatter block"
    return False, "frontmatter", "No frontmatter block found (expected ---...---)"


def check_frontmatter_field(wiki_page, field_name):
    fm_match = re.search(r'^---\s*\n(.*?)\n---', wiki_page, re.DOTALL)
    if not fm_match:
        return False, f"frontmatter-{field_name}", f"No frontmatter found (cannot check {field_name} field)"
    fm_content = fm_match.group(1)
    if re.search(rf'^{field_name}\s*:', fm_content, re.MULTILINE):
        return True, f"frontmatter-{field_name}", f"Field '{field_name}' found in frontmatter"
    return False, f"frontmatter-{field_name}", f"Field '{field_name}' not found in frontmatter"


def check_wiki_links(wiki_page, task=None):
    if re.search(r'\[\[.+\]\]', wiki_page):
        return True, "wiki-links", "Found double-bracket wiki links"
    return False, "wiki-links", "No [[...]] wiki links found"


def check_related_section(wiki_page, task=None, section_name="Related Pages"):
    pattern = rf'^#+\s*{re.escape(section_name)}'
    if re.search(pattern, wiki_page, re.MULTILINE | re.IGNORECASE):
        return True, f"section-{section_name.lower().replace(' ', '-')}", f"Found '{section_name}' section"
    return False, f"section-{section_name.lower().replace(' ', '-')}", f"No '{section_name}' section heading found"


def check_blockquote_summary(wiki_page, task=None):
    if re.search(r'^>\s+.+', wiki_page, re.MULTILINE):
        return True, "blockquote", "Found blockquote (summary)"
    return False, "blockquote", "No blockquote found (expected > summary text)"


def check_table_header(wiki_page, task=None):
    if re.search(r'\|.*?\|\n\|[\s-:]+\|', wiki_page):
        return True, "table-header", "Found table with header row"
    return None, "table-header", "No table found"


def check_title_filename(wiki_page, task):
    h1_match = re.search(r'^#\s+(.+)', wiki_page, re.MULTILINE)
    if not h1_match:
        return False, "title-filename", "No H1 title found"
    title = h1_match.group(1).strip()
    page_name = task["page_name"]
    title_normalized = title.replace(" ", "_").lower()
    page_name_normalized = page_name.lower()
    if title_normalized == page_name_normalized or page_name in title:
        return True, "title-filename", f"Title '{title}' matches filename '{page_name}'"
    return False, "title-filename", f"Title '{title}' does not match filename '{page_name}'"


def check_external_links(wiki_page, task=None):
    links = re.findall(r'\[([^\]]+)\]\(([^)]+)\)', wiki_page)
    for text, url in links:
        if not url.startswith("http://") and not url.startswith("https://"):
            return False, "external-links", f"External link '{url}' is not a full URL"
    return True, "external-links", "All external links use full URL format"


def check_category_tags(wiki_page, task=None):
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
    patterns = [
        r'(?i)^#+\s*(导航|navigation)',
        r'(?i)导航栏',
        r'^\s*-\s*\[\[.+\]\].*\n\s*-\s*\[\[.+\]\]',
    ]
    for p in patterns:
        if re.search(p, wiki_page, re.MULTILINE):
            return True, "navigation-bar", "Found navigation bar"
    return False, "navigation-bar", "No navigation bar found"


def check_markdown_format(wiki_page, task=None):
    has_heading = bool(re.search(r'^#+\s+', wiki_page, re.MULTILINE))
    has_content = len(wiki_page.strip()) > 50
    if has_heading and has_content:
        return True, "markdown-format", "Page uses Markdown format with headings"
    return False, "markdown-format", "Page does not appear to use Markdown format"


def check_overview_section(wiki_page, task=None):
    patterns = [
        r'(?i)^#+\s*(概述|overview|简介|introduction)',
    ]
    for p in patterns:
        if re.search(p, wiki_page, re.MULTILINE):
            return True, "overview-section", "Found overview section"
    return False, "overview-section", "No overview section found"


def check_key_facts_section(wiki_page, task=None):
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

    if "frontmatter" in text:
        if "type" in text and ("字段" in text or "包含" in text):
            return lambda page, task: check_frontmatter_field(page, "type"), "programmatic"
        if "created" in text:
            return lambda page, task: check_frontmatter_field(page, "created"), "programmatic"
        if "updated" in text:
            return lambda page, task: check_frontmatter_field(page, "updated"), "programmatic"
        return check_frontmatter, "programmatic"

    if "双方括号" in text or "[[" in constraint_text:
        return check_wiki_links, "programmatic"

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

    if "摘要" in text and "引用块" in text:
        return check_blockquote_summary, "programmatic"

    if "表格" in text and "表头" in text:
        return check_table_header, "programmatic"

    if "标题" in text and "文件名" in text:
        return check_title_filename, "programmatic"

    if "外部链接" in text and "url" in text:
        return check_external_links, "programmatic"

    if "分类标签" in text:
        return check_category_tags, "programmatic"

    if "导航栏" in text:
        return check_navigation_bar, "programmatic"

    if "markdown" in text and "格式" in text:
        return check_markdown_format, "programmatic"

    if "概述" in text and "章节" in text:
        return check_overview_section, "programmatic"

    if "keyfacts" in text:
        return check_key_facts_section, "programmatic"

    if "索引" in text and "index" in text:
        return None, "skip"

    return None, "ai-judge"


# ============================================================
# AI Judge
# ============================================================

def ai_judge(constraint, wiki_page, page_id=""):
    """
    用 LLM 判断 Wiki 页面是否满足约束。
    返回结构化 dict（与程序检查统一格式）。
    """
    constraint_text = constraint["content"]
    severity = infer_severity(constraint_text)

    if HAS_API:
        # 判定输入 = 约束 + 页面正文（与 prompt 一致，截断到 3000 字符）。
        # 历史缺陷：旧键只用 wiki_page[:500]，同一任务在 6 个组下的页面
        # 开头（frontmatter+标题+导语）往往相同，可能跨组共享判定结果。
        # 现改为完整判定输入的 md5 哈希，确保不同页面绝不共享缓存。
        judged_page = wiki_page[:3000]
        judge_key = hashlib.md5((constraint_text + "\u241e" + judged_page).encode("utf-8")).hexdigest()

        def _prompt_judge():
            return (
                "你是Wiki页面质量检查专家。判断以下Wiki页面是否满足给定的编辑约束。\n\n"
                f"约束规则：{constraint_text}\n\n"
                f"Wiki页面内容：\n```\n{judged_page}\n```\n\n"
                "判断该页面是否满足上述约束。\n"
                "输出必须是严格的 JSON，格式如下（不要添加额外说明）：\n"
                '{"status": "PASS" 或 "FAIL", "evidence": "如果FAIL，引用页面中缺失或违反约束的具体位置；如果PASS，说明页面中满足约束的部分。"}'
            )

        result = _cached_llm("wiki_judge_structured", [judge_key], _prompt_judge,
                             system_prompt="你是Wiki页面质量检查专家。只输出JSON。", max_tokens=400)
        if result:
            status = None
            evidence = ""
            try:
                parsed = json.loads(result)
                status = parsed.get("status", "")
                evidence = parsed.get("evidence", "")
            except Exception:
                # Fallback: parse RESULT/EVIDENCE text
                if "PASS" in result.upper() and "FAIL" not in result.upper():
                    status = "PASS"
                elif "FAIL" in result.upper():
                    status = "FAIL"
                if "EVIDENCE:" in result.upper():
                    idx = result.upper().index("EVIDENCE:")
                    evidence = result[idx + 9:].strip()
                elif "EVIDENCE：" in result:
                    idx = result.index("EVIDENCE：")
                    evidence = result[idx + 9:].strip()
                else:
                    evidence = result

            passed = status == "PASS"
            return {
                "page_id": page_id,
                "constraint_id": constraint.get("id", "?"),
                "constraint": constraint_text,
                "status": "ok" if passed else "violated",
                "evidence": evidence,
                "severity": severity,
                "method": "ai-judge",
                "check_name": "ai-judge",
            }

    return {
        "page_id": page_id,
        "constraint_id": constraint.get("id", "?"),
        "constraint": constraint_text,
        "status": "skipped",
        "evidence": "No API available for semantic check",
        "severity": severity,
        "method": "ai-judge",
        "check_name": "ai-judge",
    }


# ============================================================
# 统一检查入口
# ============================================================

def check_constraint(constraint, wiki_page, task, page_id=""):
    """
    对单条约束执行检查，返回结构化 dict。
    """
    constraint_id = constraint.get("id", "?")
    constraint_text = constraint["content"]
    severity = infer_severity(constraint_text)
    check_fn, method = determine_check_method(constraint_text)

    if method == "skip":
        return {
            "page_id": page_id,
            "constraint_id": constraint_id,
            "constraint": constraint_text,
            "status": "skipped",
            "evidence": "Skipped: requires global context",
            "severity": severity,
            "method": "skip",
            "check_name": "skip",
        }

    if method == "programmatic" and check_fn:
        passed, check_name, evidence = check_fn(wiki_page, task)
        if passed is None:
            status = "skipped"
        else:
            status = "ok" if passed else "violated"
        return {
            "page_id": page_id,
            "constraint_id": constraint_id,
            "constraint": constraint_text,
            "status": status,
            "evidence": evidence,
            "severity": severity,
            "method": "programmatic",
            "check_name": check_name,
        }

    return ai_judge(constraint, wiki_page, page_id=page_id)


def check_page(wiki_page, applicable_constraints, task, page_id=""):
    """
    对一个 Wiki 页面执行所有适用约束的检查。
    返回 (results_list, n_pass, n_fail, n_skip, n_total)
    """
    if not page_id:
        page_id = task.get("task_id", "unknown")

    results = []
    for c in applicable_constraints:
        result = check_constraint(c, wiki_page, task, page_id=page_id)
        results.append(result)

    n_pass = sum(1 for r in results if r["status"] == "ok")
    n_fail = sum(1 for r in results if r["status"] == "violated")
    n_skip = sum(1 for r in results if r["status"] == "skipped")
    n_total = len(results)

    return results, n_pass, n_fail, n_skip, n_total


if __name__ == "__main__":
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

    task = {"page_name": "John_V", "page_title": "John V", "task_id": "task01"}

    results, n_pass, n_fail, n_skip, n_total = check_page(test_page, test_constraints, task)
    print(f"Total: {n_total}, Pass: {n_pass}, Fail: {n_fail}, Skip: {n_skip}\n")
    for r in results:
        print(f"[{r['status'].upper()}] {r['constraint_id']} ({r['method']}) severity={r['severity']}")
        print(f"  Evidence: {r['evidence'][:80]}")
        print()
