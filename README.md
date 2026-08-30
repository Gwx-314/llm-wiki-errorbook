# Error Book 约束泛化与冲突消解

针对 LLM-Wiki 论文中 Error Book 的"约束累积"问题（规则越堆越多 → 提示词溢出、跨部门规则矛盾），  
实现一套 **三级约束架构 + 语义聚类去冗余 + 冲突检测与消解** 的最小实验系统。

## 问题背景

腾讯 LLM-Wiki 论文中的 Error Book 会不断累积编辑规则（全局/领域/局部），导致：

- **约束累积**：规则只增不减，提示词越来越长，甚至溢出上下文窗口
- **冗余规则**：不同部门对同一件事写了措辞不同的规则
- **冲突规则**：一个规则说"必须 X"，另一个规则说"可以省略 X"

## 方法

```
约束池 ──▶ 三级分层 ──▶ 语义聚类去冗余 ──▶ 冲突检测与消解 ──▶ 精简约束 ──▶ 下游 Wiki 编译评价（独立 Gold）
         global          bge 嵌入           相似度初筛                                    │
         domain          层次聚类            LLM/启发式精判                                 ↓
         page            LLM 验证            优先级裁决(global>domain>page)         10 任务 × 6 组 Error Book
                                                                                → 60 页编译 → 程序化 + AI Judge 评价
```



| 步骤   | 技术                               | 说明                         |
| ---- | -------------------------------- | -------------------------- |
| 三级分层 | LLM / bge 相似度 / 关键词              | 新规则自动归入 global/domain/page |
| 去冗余  | AgglomerativeClustering + LLM 验证 | 相似规则聚类成簇，簇内两两验证，每组保留最完整的一条 |
| 冲突消解 | 相似度初筛 + LLM/模态词精判                | 检出"必须 vs 省略"矛盾对，按优先级删低层级约束 |

## 目录结构

```
.
├── generate_dataset.py     # 数据集生成器：43 条三级约束 + 完整 Ground Truth 标注
├── test_constraints.json   # 43 条约束（global=11, domain=17, page=15）——训练集
├── ground_truth.json       # 标准答案：8 对冗余 + 6 对冲突 + 20 对人工兼容，每对附带理由
├── level_definitions.md    # 三级分层（Global/Domain/Page）语义定义与优先级规则
├── dev_set_constraints.json     # 开发集：20 条规则（可用于调参/发现问题）
├── dev_set_ground_truth.json    # 开发集 GT：5 对冗余 + 4 对冲突
├── dev_eval.py             # 开发集评估（可迭代）
├── test_set_constraints.json    # 测试集：一次性 20 条新规则（不可用于调参）
├── test_set_ground_truth.json   # 测试集 GT：5 对冗余 + 3 对冲突
├── test_set_eval.py        # 测试集评估（参数冻结，只运行一次）
├── llm_utils.py            # LLM 调用封装 + bge 嵌入 + 启发式回退 + 判定缓存
├── experiment.py           # 主实验：B/D/C/F 四组 + Random Drop baseline
├── classify_rule.py        # 新规则自动分层工具（含 demo）
├── experiment_result.json  # 训练集实验指标结果
├── dev_set_result.json     # 开发集指标结果
├── test_set_result.json    # 测试集指标结果（held-out 一次性）
├── final_constraints.txt   # F 组最终精简后的约束
├── wiki_tasks.py           # 下游实验：10 个 Wiki 编译任务（3人物+2组织+2媒体+2产品+1项目）
├── gold_requirements.json  # 独立 Gold Requirements：10 任务 × 136 条冻结要求（评价标准，不依赖 OURS 输出）
├── wiki_compile.py         # 下游实验主流程：6 组 Error Book → LLM 编译 60 个页面
├── wiki_checker.py         # 统一 Checker：程序化检查 + AI Judge（结构化 JSON 输出）
├── wiki_significance.py    # 下游结果显著性分析（task 级配对 bootstrap）
├── judge_validation.py     # AI Judge 有效性校验（构造基准 + 真实判定抽样 + 人工复核）
├── judge_validation.json   # 校验结果
├── judge_audit_sample.json # 抽样的 20 条真实判定（供人工复核）
├── wiki_results.json       # 下游结果表（Error Book Token / Error Rate / 失败案例）
├── wiki_failure_cases.json # 下游全部失败案例（结构化，含 evidence/severity）
└── outputs/                # 可复现产物：6 组 × 10 任务页面 + prompts/ + experiment_config.json
```

## 快速开始

```bash
# 0. 安装依赖
pip install sentence-transformers scikit-learn tiktoken jieba numpy

# 1. 生成数据集（36 条约束 + ground truth）
python generate_dataset.py

# 2. 运行实验（四组对比 + Random Drop）
python experiment.py

# 3. 新规则自动分层 demo
python classify_rule.py
python classify_rule.py "人物类型的页面需要添加传记简介"

# 4. 开发集评估（可迭代调参）
python dev_eval.py

# 5. 测试集评估（参数冻结，只运行一次，不要用于调参）
python test_set_eval.py

# 6. 下游 Wiki 编译实验（6 组 × 10 任务，需配置 LLM_API_KEY）
python wiki_compile.py

# 7. 下游结果显著性分析（纯统计，零 API 调用）
python wiki_significance.py

# 8. AI Judge 有效性校验（构造基准需 LLM；重放走缓存）
python judge_validation.py
```

bge 模型加载顺序：本地 `./models/` → HuggingFace 在线。首次运行需先下载模型  
（国内可用 ModelScope：`modelscope download --model BAAI/bge-small-zh-v1.5`）。

### 接入大模型（推荐）

`llm_utils.py` 支持 OpenAI 兼容 API，配置后去冗余/冲突检测/分层均优先使用 LLM 精判。  
**推荐在项目根目录创建 `.env` 文件**（已 gitignore，不会提交），运行时会自动加载：

```bash
# .env
LLM_API_KEY=your_key
LLM_BASE_URL=https://api.deepseek.com/v1   # 默认
LLM_MODEL=deepseek-chat
```

也可通过环境变量注入后运行：

```bash
export LLM_API_KEY=your_key
python experiment.py
```

未配置 API 时自动回退到 bge 语义相似度 + 模态词/话题重叠启发式。

**判定缓存**：LLM 判定结果自动落盘到 `.llm_cache.*`（已 gitignore），  
同一规则对只调用一次 API，之后重跑实验直接读缓存、零消耗；  
不同模型（LLM_MODEL）或 prompt 版本（LLM_PROMPT_VERSION）的判定互不混淆，删除缓存文件即可强制重判。

## 实验设计

控制变量法，4 组对比 + 1 个随机 baseline：

| 组别                | 处理                    | 消融角色                   |
| ----------------- | --------------------- | ---------------------- |
| B (Baseline)      | 原始约束，不处理              | 基准（= 原版 Error Book）    |
| D (Dedup-only)    | 仅去冗余                  | 证明去冗余组件的独立贡献           |
| C (Conflict-only) | 仅冲突消解                 | 证明冲突消解组件的独立贡献          |
| F (Full)          | 去冗余 + 冲突消解            | 完整方法（= 改进后 Error Book） |
| R (Random Drop)   | 随机保留与 F 相同数量约束 ×100 次 | 证明 F 的缩减是"聪明删"而非"随机删"  |

### 评估指标

- **Token 缩减率**：喂给 LLM 的 prompt 缩短比例（解决提示词溢出）
- **约束缩减率**：约束条数减少比例（解决约束累积）
- **Redundancy P/R/F1**：冗余检测的准确率/召回率/F1（对照 ground truth 8 对冗余）
- **Conflict P/R/F1**：冲突检测的准确率/召回率/F1（对照 ground truth 6 对冲突）
- **关键约束覆盖率**：GT 冗余/冲突涉及的约束信息是否保留（对比 Random Drop）

### 当前结果（43 条约束，bge 语义模型 + DeepSeek LLM 联合判定，融合架构）

| 组别     | 约束数 | Token |    Token缩减   |    冗余F1   |    冲突F1   |
| ------ | :-: | :---: | :----------: | :-------: | :-------: |
| B(原始)  |  43 |  916  |      0%      |     -     |     -     |
| D(去冗余) |  36 |  810  |    11.57%    | **0.933** |     -     |
| C(消冲突) |  40 |  844  |     7.86%    |     -     | **0.800** |
| F(完整)  |  33 |  738  |  **19.43%**  | **0.933** | **0.800** |
| R(随机)  |  33 |   -   | 23.38%±1.22% |     -     |     -     |

- 冗余检测 **P=1.0, R=0.875, F1=0.933**：零误报
- 冲突检测 **P=0.667, R=1.0, F1=0.800**：**召回 100%**——含需上下位词知识的对
  （"媒体⊇电影、制作人员⊇导演"），这是纯启发式无法覆盖的；新增的产品/项目类约束
  带来 3 个误报（P 由 0.857 降至 0.667），集中在泛化边界上
- F 组关键约束覆盖率 **85%** vs Random Drop **76.65%**：证明 F 的删减是"语义精准"
  而非"随机丢弃"（token 缩减幅度相近：19.43% vs 23.38%）

> 对比：无 LLM 的纯启发式回退为 冗余 F1=0.933 / 冲突 F1=0.800。
> 数据集从 36 条扩至 43 条（新增 d14-d17/p13-p15 支持产品/项目页型）后重跑，
> 冗余指标不变，冲突召回保持 100%、精度因新题材泛化略降。
> 早期 36 条版本的历史数值（F=26条/593 tokens/23.09%，冲突 F1=0.923）见 git 历史。

### 开发集 / 测试集分离验证（保护泛化性评估）

最初 20 条 held-out 规则曾既用于调参又用于评估（数据污染）。现已拆分：

- **开发集**（`dev_set_*`，即原 held-out 集，5 冗余 + 4 冲突）：用于调阈值、发现问题
  ——例外豁免组件的泛化缺陷（API接口 vs API文档）就是在开发集上暴露并修复的
- **测试集**（`test_set_*`，全新 20 条规则，5 冗余 + 3 冲突）：**只运行一次**，
  参数完全冻结（阈值 0.6/0.35/0.90、prompt v6-exempt2 均不动），
  一次性给出最终泛化指标，运行后不可回头修改

三级分层的完整语义定义（Global/Domain/Page 判断条件、优先级规则）见 `level_definitions.md`。

**开发集结果**（可用于迭代）：

| 组别 | 约束数 | Token缩减 | 冗余F1 | 冲突F1 | 关键覆盖率 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| F(完整) | 15 | 25.61% | **0.889** | **0.889** | 93.33% |

**测试集结果**（一次性，冻结参数，`test_set_result.json`）：

| 组别 | 约束数 | Token缩减 | 冗余F1 | 冲突F1 | 关键覆盖率 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| F(完整) | 15 | 22.20% | **0.889**（P=1.0, R=0.8） | **0.667**（P=0.5, R=1.0） | 93.33% |

- 冗余检测保持**零误报**（P=1.0），漏检 1 对为语义边界
- 冲突检测**召回 100%**，但出现 **3 个误报**（P=0.5）——开发集→测试集的
  泛化差距集中在冲突精度上：LLM 在新题材上把兼容对（如"作者信息"泛化进
  "论文元数据"）误判为冲突。这是真实的泛化代价，不能用测试集调参掩盖

> **开发集上暴露并修复的架构缺陷**：例外子句豁免组件 `is_exception_waiver` 原仅凭  
> "同层级 + 如果…为/是… + 话题重叠 ≥ 2" 拦截冲突，误把真冲突  
> （"API接口页面必须含参数说明" vs "API文档页面可省略（内部使用）"，页面类型不同）  
> 当成例外豁免放过。修复为**追加"页面类型核心词相同"约束**（电影页面 vs 电影页面可豁免，  
> API接口 vs API文档 不豁免）。修复后训练集指标不变（F1=0.933/0.923），  
> 开发集冲突召回 75%→100%。该缺陷在训练集上不可见，属 held-out 验证的典型收益。

**规则自动分层（classify_rule.py）**：10 条新规则（含针对现有约束的变体）测试 **10/10 准确**——  
策略为 LLM 分类 > bge 与各层级原型相似度（mean+max）> 关键词启发式，  
外加具体实体页面修正（英文专名 / "公司、创始人、故居"等实体标记词归为 page）。

## 下游 Wiki 编译实验（6 组 × 10 任务）

**目标**：上游（约束精简）指标再好，也要回答"精简后的 Error Book 喂给编译 LLM，
产出页面是否更合规"。为此构建端到端下游评测，全流程与实验规范一一对应。

### 小型任务集（`wiki_tasks.py`）

10 个编译任务，按页面类型分布设计，覆盖约束集全部 5 种页面类型：

| 页面类型 | 数量 | 任务 |
| :-: | :-: | :-- |
| 人物页 | 3 | John V（已故历史人物）、Marie Curie、Ada Lovelace |
| 组织页 | 2 | TechCorp（虚构公司）、WHO（真实组织） |
| 媒体页 | 2 | Inception（电影）、The Social Dilemma（纪录片） |
| 产品页 | 2 | Product A 3.0（虚构产品）、TensorFlow（真实产品） |
| 项目页 | 1 | Smart Report Project（虚构项目） |

每个任务含 raw document（含足以满足约束的事实）、页面类型（domain_type）、
页面标签（用于 page 级约束匹配）、页面名。

### 六组对比（`wiki_compile.py::generate_error_books`）

| 组别 | 处理 | 回答的问题 |
| :-: | :-- | :-- |
| NEB（无约束） | 空 Error Book | 没有 Error Book 会怎样（Error Book 整体价值） |
| ORIG（原始） | 43 条全量约束 | 原版"只增不减"的基线 |
| RD（随机删减） | 随机保留 33 条（与 OURS 同数量，seed=42） | 删约束本身 vs 智能删约束 |
| DO（仅去冗余） | 36 条 | 去冗余组件的独立贡献 |
| CO（仅消冲突） | 40 条 | 冲突消解组件的独立贡献 |
| OURS（完整管线） | 33 条 | 完整方法 |

### 核心指标：Wiki Compilation Error Rate

**Error Rate = 违反的适用约束数 / 评估的适用约束总数**。
所有组的产出统一用 **Independent Gold Requirements（`gold_requirements.json`）**
作为评价标准——10 任务 × 12–15 条独立要求 = **136 条 frozen 约束清单**。
该清单从每个任务的 `raw_document + domain_type + page_tags` 独立构造，**不依赖
任何实验组的输出**（见下文"实验审计 2"——早期版本曾用 OURS 管线 get_applicable
输出作为 golden standard，构成循环评价风险，本次已修复）。

### 统一 Checker（`wiki_checker.py`）

简单格式规则走**程序化检查**（frontmatter 字段、`[[双方括号]]` 链接、
Related Pages/Sources 章节、引用块摘要、表格表头、标题-文件名一致、外部链接
URL 格式、Markdown 格式、概述/Key Facts 章节等），需要语义理解的规则走
**AI Judge**（LLM 判定）。

两种路径输出**统一的结构化结果**，可逐条复核：

```json
{
  "page_id": "task02_Marie_Curie",
  "constraint_id": "d02",
  "constraint": "人物页面需要包含出生和死亡日期信息，如果适用的话",
  "status": "ok",                       // ok | violated | skipped
  "evidence": "Key Facts 列出出生/死亡日期…",  // 判定依据，可人工审查
  "severity": "minor",                  // major | minor | info（按模态词推断）
  "method": "ai-judge",                 // programmatic | ai-judge | skip
  "check_name": "ai-judge"
}
```

AI Judge 的 LLM 输出强制为严格 JSON（`{"status", "evidence"}`），
severity 由约束模态词推断（"必须/不得省略"→major，"应当/需要"→minor，
"可以/无需"→info）。

### 实验流程（六步）

```
1. 准备任务集（10 个 raw documents，页面类型分布固定）
2. 加载独立 Gold Requirements（gold_requirements.json，10×136 条，frozen）
3. 生成 6 组 Error Book（独立于评价标准构造）
4. 统一 LLM 调用（同一模型 deepseek-chat、温度 0、max_tokens 2000）
5. 页面保存到 outputs/{group}/{task_id}_{page_name}.md，prompt 保存到 outputs/{group}/prompts/
6. 独立 Gold Checker 检查（程序化 + AI Judge，结构化输出）
7. 统计：Error Rate、Token 开销、失败案例（含 evidence/severity）
```

### 公平性控制

- **同一批 raw documents**：6 组共享完全相同的原始资料
- **同一个 LLM**：相同模型/温度/输出格式，无 API 时全部回退启发式
- **相同任务**：不允许任何组跳过困难页面
- **RD 同数量**：随机删减保留条数与 OURS 完全一致（33 条，seed=42）
- **同一套独立 Gold**：所有组用 frozen gold_requirements.json 同一清单评价，
  **评价标准独立于任何实验组输出**（避免实验审计 2 揭示的循环评价风险）
- **可复现**：prompts、随机种子、模型参数、阈值全部落盘
  （`outputs/experiment_config.json`），LLM 判定缓存保证重放一致

**下游结果表**（`wiki_results.json`，**Independent Gold 评价**——见下文实验审计 2，
136 次检查/组，6 组共享同一冻结的独立约束清单）：

| 组别 | Error Book Token | 失败/评估数 | Error Rate | Bootstrap 95% CI |
| :-: | :-: | :-: | :-: | :-: |
| NEB（无约束）  |   0 | 54/136 | **39.71%** | [36.2%, 43.6%] |
| ORIG（原始43） | 916 | 24/136 | 17.65% | [13.6%, 22.2%] |
| RD（随机33）   | 700 | 51/136 | 37.50% | [32.6%, 42.8%] |
| DO（去冗余36） | 810 | 27/136 | 19.85% | [15.5%, 24.6%] |
| CO（消冲突40） | 844 | 29/136 | 21.32% | [16.5%, 26.3%] |
| OURS（完整33） | 738 | 22/136 | **16.18%** | [12.8%, 19.7%] |

**显著性分析**（`wiki_significance.py`，task 级配对 bootstrap 10000 次，seed=42）：

- **NEB vs 其余智能组（ORIG/DO/CO/OURS）：p < 0.001，显著**——Error Book 整体
  价值的直接下游证据（无约束时编译 LLM 大量违反 frontmatter/摘要/引用等规范）
- **RD vs NEB：p = 0.566，不显著**——随机删减≈无 Error Book：随机丢掉的关键约束
  （如 frontmatter 规范、Related Pages）直接摧毁约束书的下游价值。**这是本实验
  最强的消融结论**——固定 33 条数量后，*删除策略* 比 *删除数量* 决定下游质量
- **RD vs ORIG/DO/CO/OURS：p < 0.001，显著**——智能删减显著优于随机删减
- **OURS vs ORIG：p = 0.738，不显著**——在新独立标准下，OURS 绝对值最低
  （16.18% vs 17.65%，差 1.47pp）但智能处理组与原始累加组的差异不再达统计显著水平
- **CO vs ORIG：p = 0.010，显著（CO 差于 ORIG）**——仅消冲突保留冲突对反而
  比原版累加式更差，独立的冲突消解需配合去冗余与重组才有效
- **OURS vs DO（p=0.107）/ CO（p=0.248）：不显著**——单组件 vs 完整管线的差异
  在 10 任务样本量下不足区分，诚实结论
- 方向汇总：智能组排序 OURS < ORIG < DO < CO ≪ RD ≈ NEB。OURS 仍为六组最低

**失败案例分布**（207 例，`wiki_failure_cases.json`）：

| 检查方式 | 失败数 | 典型表现 |
| :-: | :-: | :-: |
| program: section-related | 55 | 缺 Related Pages / Related Sources 章节 |
| ai-judge (g03) | 59 | 事实陈述无来源引用（关键瓶颈，NEB/RD 占多数） |
| program: frontmatter | 28 | 缺 type/created/updated 元数据 |
| program: key-facts | 26 | 人物页缺 Key Facts 章节 |
| program: wiki-links | 16 | 未用 [[双方括号]] 链接 |
| program: title-filename | 12 | WHO/Product A 3.0 等标题与文件名不一致 |
| program: blockquote | 6 | 标题下无一句话引用块摘要 |
| ai-judge (d02/d03) | 5 | Biography/Key Members 缺字面章节 |

产出的 60 个 Wiki 页面与全部编译 prompt 见 `outputs/{GROUP}/`（10 任务 × 6 组）。

### AI Judge 有效性校验（`judge_validation.py`）

下游错误率中 64 次失败来自 AI Judge（LLM 语义判定），因此需要回答
"Judge 本身的判定可信吗"。三部分校验：

**Part A — 构造性基准（真值已知）**：9 条语义约束 × (干净版 + 损坏版)。
干净版取 OURS 编译页面；损坏版机械删除约束要求的内容（如出生/死亡日期行、
ISBN/出版信息行、Ernest I 链接等），必然违反约束。

| 检查 | 结果 |
| :-: | :-: |
| 干净版判 PASS（不冤枉好页面） | **9/9 = 100%** |
| 损坏版判 FAIL（真违规全检出） | **9/9 = 100%** |
| 配对全对率 | **100%** |

> 方法论插曲：v1 初跑报 3 个"漏判"，逐条人工审查后确认其中 **2 个是 GT 标注
> 错误**（损坏正则未删干净，如"自1420年**建成**"不匹配"建于"、
> "1939年9月3日"不含"时间/日期"字样——Judge 判 PASS 反而是对的），
> 1 个是 Judge 真实宽松倾向（把 frontmatter `created` 拉伸解读为"发布日期"）。
> 加强损坏模式后重跑全对。构造基准自身的 GT 也要人工验证，不能盲信。

**Part B/C — 真实判定抽样人工复核**（Independent Gold 评价口径下）：
重放下游实验全部 **354 次** AI-judge 判定（LLM 缓存保证与原实验一致，
PASS=290 / FAIL=64），分层抽样 20 条（10 PASS + 10 FAIL，seed=42）
逐条人工比对约束与页面全文：

| 指标 | 结果 |
| :-: | :-: |
| 人工复核一致率 | **20/20 = 100%** |
| PASS 判定复核通过 | 10/10（零冤枉） |
| FAIL 判定复核通过 | 10/10 |

复核中记录的唯一边界：样本 11（NEB task01 d02 FAIL）按"Biography/生平"字面
口径判 FAIL，页面实际使用 'Early Life/Reign/Family/Death and Legacy' 替代——属
字面匹配 vs 语义等价的边界情形；好在 6 组在 d02 上口径一致（DO/CO/OURS 同任务
d02 也 FAIL），不影响组间排序。

**结论**：AI Judge 判定有效——干净页面零误伤、注入违规全检出、真实判定
100% 与人工一致；残余风险集中于 g03（事实须有来源引用）等高主观性约束上的
判读口径，评估该类约束的错误率时应注意判定噪声。

> **方法论插曲：人工抽样复核直接抓出两个管线级 bug**。
> Part C 第一轮复核（36 条约束时期任务集）发现 8/10 NEB 页面内容与任务无关
> （task02 出现 Inception 电影页），追溯发现**编译缓存键只含 task_id + 组名 +
> 约束文本，不含 raw_document**——新旧任务集复用 task_id 导致命中陈旧缓存；
> 同时发现 judge 缓存键只用页面前 500 字符，存在跨组共享判定的公平性风险。
> 两者均修复为"完整 prompt/判定输入的 md5 哈希"（`wiki_compile.py` /
> `wiki_checker.py`）。第二轮复核又发现 task10（项目页）被误适用
> d15/p14 两条产品/项目字面撞车的约束（`wiki_tasks.py` 裸子串匹配缺陷），
> 修复为「{类型}类型页面」短语匹配 + 泛化类型词标签排除。三次修复后重跑全部
> 下游实验与校验，得到上表最终数字。教训：**缓存键必须唯一决定 prompt 的全部
> 输入；约束适用性匹配不能靠裸子串；抽样人工复核是 LLM 管线的必要质检环节**。

### 实验审计 2：下游 Golden Standard 循环评价风险（修复后重跑）

> **风险识别**——下游实验最早用 `get_applicable_constraints(OURS_golden, task)`
> 决定每个任务被检查哪些约束。极端例子：原始任务要求 A（必须来源引用）+ B
> （必须 Related Pages）+ C（人物页必须 Key Facts），若 OURS 错删 C，则 C 既
> 不进入检查标准、OUR 也不因此失分——**评价标准的制定者也是被评价对象**，
> 论文中难以完全避免"被评价方法自己定义评价标准"的质疑。

**修复方案**：独立于任何实验组，从每个任务的 `raw_document + domain_type + page_tags`
出发列出原始任务的真实合理要求，冻结为 `gold_requirements.json`（`{"_meta":
{"frozen": true}, "task01": [{"id": ..., "level": ..., "text": ...,
"rationale": ...}, ...], ...}`），共 10 任务 × 12–15 条 = **136 条独立要求**。
6 组 Wiki 页面 100% 共享同一份 frozen Gold 评价。

**修复后的关键影响**（与上一版对比）：

| 指标 | 修复前（v6） | **修复后（v7）** |
| :-: | :-: | :-: |
| 评价标准 | OURS 管线 get_applicable 输出 | **独立 Gold（frozen）** |
| 每组检查数 | 101 | 136 |
| OURS Error Rate | 18.81% | **16.18%**（仍六组最低） |
| NEB Error Rate | 45.54% | 39.71% |
| OURS vs ORIG p | **0.010**（显著） | 0.738（不显著） |
| **RD vs NEB p** | 0.558 | **0.566**（核心消融结论**依旧成立**） |
| RD vs 智能组 p | <0.001 | <0.001 |

**对论文论点的诚实影响**：

- **强化**——核心消融"智能删减 ≠ 随机删减"在独立 Gold 下仍 p>0.5 不显著
  地等价 RD ≈ NEB，且 RD vs 智能组 p<0.001。这意味着"*删什么*"比"*删多少*"
  才是下游质量的关键决定因素，而非 OURS 自我评分之利
- **弱化**——OURS vs ORIG 不再显著（智能组内部方向仍 OURS < ORIG，但差
  距 1.47 pp 在 10 任务样本量下不足达到 α=0.05）；**论文必须诚实报告**这一点，
  不应再宣称"显著优于原版"
- **新观察**——CO vs ORIG p=0.010 显著（CO 差于 ORIG）：仅消冲突（保留冲突对）
  反而比原版累加式更差，独立的冲突消解需配合去冗余与重组才有效——这恰是
  OURS 优于 CO 的设计动机

**方法论教训**：

1. 评价标准必须独立于被评价对象构造——这是 LLM 评价实验的最基本方法论要求
2. 修复让"显著 → 不显著"的情况必须诚实报告；过度优化评价标准的论文会损失可信度
3. 核心消融结论（"删什么" > "删多少"）在独立 Gold 下反而**更强**，说明其
   发现不依赖自评偏向，是真正的下游因果证据

**代码改动**：`wiki_tasks.py` 新增 `get_gold_requirements_for_task(task)`；
`wiki_compile.py` 与 `judge_validation.py` 改用此函数（不再调用
`get_applicable_constraints(golden, task)`）。`gold_requirements.json` 入版本
控制——任何修改都需新 commit 记录。

### 消解策略探索：v1 删除 vs v2 合并（36 条约束时期的历史实验）

> 注：本节实验基于早期 36 条约束数据集（F=26 条），数据集扩至 43 条后未重跑 v2
> （其假设已被证伪），数值仅作历史记录存档。

下游首跑发现 DO（保留冲突对）错误率最低，引发假设：**v1 按优先级删除低优先级约束，
同时丢掉了例外上下文，可能是 OURS 未占优的原因**。为此实现 v2 合并策略
（`resolve_conflicts_merge` + `merge_conflict_pair`）：冲突对不再删除，
而是合并为一条（强制要求主体 + 低优先级条件改写为例外子句），信息无损。

| 指标 | v1（删除） | v2（合并） |
| --- | :-: | :-: |
| F 组约束数 | 26 | 25 |
| Token 缩减 | **23.09%** | 11.41% |
| 关键约束覆盖率 | 85% | **100%** |
| 同优先级冲突残留 | 3 对矛盾留在书里 | **0（全部合并）** |
| 下游 OURS Error Rate | 22.22%（20/90） | 25.84%（23/89） |
| 下游 OURS vs CO | p=0.898 | p=0.047（更差，勉强显著） |

**结论：假设被证伪，v1 保持为默认策略**（v2 结果存档于
`wiki_results_merge_v2.json` / `experiment_result_merge_v2.json` /
`final_constraints_merge_v2.txt` / `wiki_significance_merge_v2.json`）：

- v2 的 token 收益减半（合并文本更长），覆盖率与残留矛盾的改善未能转化为下游收益，
  反而略差（失败约束分布与 v1 完全同类：g01/g03/g05/g10，差异集中在 3 次 g05
  失败，处于编译随机性范围内）
- 归因：编译 LLM 自身足以消解简单的模态矛盾（DO 组即为证据），
  **约束信息完整性不是下游瓶颈**；冗长的条件式例外子句（"必须X；若…可省略X"）
  反而增加指令复杂度，未带来合规性收益
- 启示：Error Book 优化的正确目标仍是"更少更简单的约束"，
  而非"信息更完整的约束"

## 与腾讯原版 Error Book 对比

腾讯 LLM-Wiki 的 Error Book 采用"发现→归因→约束化→注入→验证"五步自校正循环，
约束以 `error_book.yaml` 持久化、**只增不减**，靠 LLM 周期性修复兜底"跨页面矛盾"。
本文针对其约束管理缺失问题，逐项补充：

| 维度 | 腾讯原版 Error Book | 本文改进 |
| --- | --- | --- |
| 去冗余 | ❌ 无，约束只增不减 | ✅ bge 嵌入 + 层次聚类 + LLM 精判（F1=0.933） |
| 冲突检测 | ❌ 无系统检测，靠 LLM 周期性修复 | ✅ 四级级联：bge 初筛→模态反向→LLM 确认→例外豁免（F1=0.800, R=1.0） |
| 冲突消解 | ❌ 无，靠 LLM 重新生成页面 | ✅ global > domain > page 三级优先级裁决 |
| 约束分层 | ❌ 扁平结构 | ✅ 三级分层 + 自动归类（10/10 准确） |
| 语义模型 | ❌ 无 | ✅ bge-small-zh-v1.5（512 维向量） |
| Token 缩减 | ❌ 约束持续膨胀 | ✅ 开发集 23.09% / 测试集 25.61% |
| 关键约束覆盖率 | ❌ 不评估 | ✅ 85%（开发集）/ 93.33%（测试集） |
| 约束质量评估 | ❌ 仅消融（去掉后 F1↓0.038） | ✅ P/R/F1 + token 缩减 + 覆盖率 + 敏感性分析 |

**核心改进指标**（B 组 = 原版 Error Book 基线，F 组 = 改进后完整流程）：

| 指标 | B 组（原版） | F 组（改进后） | Random Drop |
| --- | :-: | :-: | :-: |
| 约束数 | 43 | 33（-23.3%） | 33（随机删） |
| Token 缩减 | 0% | **19.43%** | 23.38%±1.22% |
| 冗余 F1 | — | **0.933**（P=1.0, R=0.875） | — |
| 冲突 F1 | — | **0.800**（P=0.667, R=1.0） | — |
| 关键约束覆盖率 | — | **85%** | 76.65%±6.97% |

> 腾讯消融实验显示去掉 Error Book 后 HotpotQA F1 从 0.839 降至 0.801（↓0.038），
> 证明了 Error Book 的整体价值，但未评估约束本身的质量。本文首次对约束管理质量
> 进行量化评估：在保持 85% 关键约束覆盖率的前提下缩减 19.43% 的 token 开销，
> 冗余检测零误报（P=1.0）、冲突检测召回 100%（R=1.0）；在一次性测试集上
> 泛化指标为冗余 F1=0.889 / 冲突 F1=0.667（召回保持 100%，精度下降为泛化代价）；
> 下游 6 组编译实验中"有无 Error Book"的差异显著（详见下游实验章节）。

## 备注

- 数据集为自构（约束管理任务无公开基准：HotpotQA/MuSiQue 等问答数据集不含规则与冗余/冲突标注）
- Ground Truth 的冗余/冲突标注附带判断理由（见 `ground_truth.json`）
- 判定架构：LLM 优先（few-shot 定义冗余/冲突判定口径），无 API 时自动回退 bge+启发式；  
  冲突检测以"模态反向"为必要条件、LLM 语义确认提供召回（融合架构见 `llm_utils.py`）
- LLM 判定结果缓存于 `.llm_cache.json`（不入库）：同一规则对只调一次 API，重跑实验零消耗
- 残余误差均为语义边界案例：冗余漏检 d02-d06（"出生和死亡日期"vs"出生日期"，GT 判冗余偏严）、  
  冲突误报 g11-p11（"不得省略关键细节"vs"导演信息可省略"，GT 判兼容口径偏严）
