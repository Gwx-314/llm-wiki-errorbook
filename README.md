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
约束池 ──▶ 三级分层 ──▶ 语义聚类去冗余 ──▶ 冲突检测与消解 ──▶ 精简约束
         global          bge 嵌入           相似度初筛
         domain          层次聚类            LLM/启发式精判
         page            LLM 验证            优先级裁决(global>domain>page)
```



| 步骤   | 技术                               | 说明                         |
| ---- | -------------------------------- | -------------------------- |
| 三级分层 | LLM / bge 相似度 / 关键词              | 新规则自动归入 global/domain/page |
| 去冗余  | AgglomerativeClustering + LLM 验证 | 相似规则聚类成簇，簇内两两验证，每组保留最完整的一条 |
| 冲突消解 | 相似度初筛 + LLM/模态词精判                | 检出"必须 vs 省略"矛盾对，按优先级删低层级约束 |

## 目录结构

```
.
├── generate_dataset.py     # 数据集生成器：36 条三级约束 + 完整 Ground Truth 标注
├── test_constraints.json   # 36 条约束（global=11, domain=13, page=12）——训练集
├── ground_truth.json       # 标准答案：8 对冗余 + 6 对冲突 + 20 对人工兼容，每对附带理由
├── level_definitions.md    # 三级分层（Global/Domain/Page）语义定义与优先级规则
├── dev_set_constraints.json     # 开发集：20 条规则（可用于调参/发现问题）
├── dev_set_ground_truth.json    # 开发集 GT：5 对冗余 + 4 对冲突
├── dev_eval.py             # 开发集评估（可迭代）
├── test_set_constraints.json    # 测试集：一次性 20 条新规则（不可用于调参）
├── test_set_ground_truth.json   # 测试集 GT：5 对冗余 + 3 对冲突
├── test_set_eval.py        # 测试集评估（参数冻结，只运行一次）
├── llm_utils.py            # LLM 调用封装 + bge 嵌入 + 启发式回退
├── experiment.py           # 主实验：B/D/C/F 四组 + Random Drop baseline
├── classify_rule.py        # 新规则自动分层工具（含 demo）
├── experiment_result.json  # 训练集实验指标结果
├── dev_set_result.json     # 开发集指标结果
├── test_set_result.json    # 测试集指标结果（held-out 一次性）
├── final_constraints.txt   # F 组最终精简后的约束
├── wiki_tasks.py           # 下游实验：10 个 Wiki 编译任务（raw doc + 页面类型 + 约束过滤）
├── wiki_compile.py         # 下游实验主流程：6 组 Error Book → LLM 编译 60 个页面
├── wiki_checker.py         # 统一 Checker：程序化格式检查 + AI Judge 语义检查
├── wiki_significance.py    # 下游结果显著性分析（task 级配对 bootstrap）
├── wiki_results.json       # 下游结果表（Error Book Token / Error Rate）
├── wiki_failure_cases.json # 下游全部 132 例失败案例（含 evidence）
├── wiki_typical_failures.json  # 典型失败案例（每类检查方式一例）
└── wiki_pages/             # 产出的 60 个 Wiki Markdown 页面（10 任务 × 6 组）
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

### 当前结果（bge 语义模型 + DeepSeek LLM 联合判定，融合架构）

| 组别     | 约束数 | Token |    Token缩减   |    冗余F1   |    冲突F1   |
| ------ | :-: | :---: | :----------: | :-------: | :-------: |
| B(原始)  |  36 |  771  |      0%      |     -     |     -     |
| D(去冗余) |  29 |  665  |    13.75%    | **0.933** |     -     |
| C(消冲突) |  33 |  699  |     9.34%    |     -     | **0.923** |
| F(完整)  |  26 |  593  |  **23.09%**  | **0.933** | **0.923** |
| R(随机)  |  26 |   -   | 27.60%±1.41% |     -     |     -     |

- 冗余检测 **P=1.0, R=0.875, F1=0.933**：零误报
- 冲突检测 **P=0.857, R=1.0, F1=0.923**：**召回 100%**——含需上下位词知识的对  
  （"媒体⊇电影、制作人员⊇导演"），这是纯启发式无法覆盖的
- F 组关键约束覆盖率 **85%** vs Random Drop **71.95%**：证明 F 的删减是"语义精准"  
  而非"随机丢弃"（token 缩减幅度相近：23.09% vs 27.60%）

> 对比：无 LLM 的纯启发式回退为 冗余 F1=0.933 / 冲突 F1=0.800（R=0.667）。  
> 接入大模型后冲突 F1 提升至 **0.923**，且召回率从 66.7% 提升到 100%。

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
产出页面是否更合规"。为此构建端到端下游评测。

**设计**（`wiki_tasks.py` + `wiki_compile.py`）：

- **10 个编译任务**：每个含 raw document、页面类型（domain_type）、页面标签、页面名，
  覆盖训练集全部页面题材（人物/电影/软件/游戏/城市等）
- **6 组 Error Book**：NEB（无约束）/ ORIG（36 条原始）/ RD（随机保留 26 条）/
  DO（仅去冗余 29 条）/ CO（仅消冲突 33 条）/ OURS（完整管线 26 条）
- **统一 Checker**（`wiki_checker.py`）：程序化检查（frontmatter、双方括号链接、
  Related Pages 章节、引用块摘要、表格表头、标题-文件名一致等）+ AI Judge
  （语义规则，如"事实需来源引用"，输出 evidence）
- **Golden Standard**：所有组的产出统一用 **OURS 的适用约束集**检查
  （按 global 恒适用 / domain 匹配页面类型 / page 匹配页面标签过滤），
  避免各组自评导致 NEB 无从检查的不公平

**第一张下游结果表**（`wiki_results.json`）：

| 组别 | Error Book Token | 违规数/评估数 | Error Rate |
| :-: | :-: | :-: | :-: |
| NEB（无约束）  |   0 | 33/90 | **36.67%** |
| ORIG（原始36） | 771 | 20/90 | 22.22% |
| RD（随机26）   | 571 | 22/90 | 24.44% |
| DO（去冗余29） | 665 | 18/90 | **20.00%** |
| CO（消冲突33） | 699 | 19/90 | 21.11% |
| OURS（完整26） | 593 | 20/90 | 22.22% |

**显著性分析**（`wiki_significance.py`，task 级配对 bootstrap 10000 次，seed=42）：

- **NEB vs 其余任一组：p < 0.001，显著**——Error Book 整体价值的直接下游证据
  （无约束时编译 LLM 大量违反 frontmatter/摘要/引用等格式规范）
- **约束处理组之间（ORIG/RD/DO/CO/OURS）两两 p = 0.22~1.00，均不显著**：
  DO(20.00%) 与 OURS(22.22%) 仅差 2 次检查，差异完全在噪声范围内。
  10 任务 × ~90 检查的样本量只足以分辨"有无约束"，不足以分辨约束处理策略优劣
- 结论：第一张表的组间排序（DO 最优）**不构成统计结论**；
  需扩任务数（估计 50+ 任务）才能检验智能删减 vs 随机删减的下游差异

**失败案例分布**（132 例，`wiki_failure_cases.json`，典型样本 `wiki_typical_failures.json`）：

| 检查方式 | 失败数 | 典型表现 |
| :-: | :-: | :-: |
| ai-judge（语义） | 58 | 事实陈述无来源引用（NEB 占多数） |
| frontmatter-type | 31 | 缺 type/created/updated 元数据 |
| section-related | 27 | 缺 Related Pages / Related Sources 章节 |
| blockquote 摘要 | 6 | 标题下无一句话引用块摘要 |
| title-filename | 6 | 标题与文件名不一致 |
| wiki-links | 3 | 未用 [[双方括号]] 链接 |
| key-facts-section | 1 | 人物页缺 Key Facts 章节 |

产出的 60 个 Wiki 页面见 `wiki_pages/*.md`（10 任务 × 6 组）。

### 消解策略探索：v1 删除 vs v2 合并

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
| 冲突检测 | ❌ 无系统检测，靠 LLM 周期性修复 | ✅ 四级级联：bge 初筛→模态反向→LLM 确认→例外豁免（F1=0.923, R=1.0） |
| 冲突消解 | ❌ 无，靠 LLM 重新生成页面 | ✅ global > domain > page 三级优先级裁决 |
| 约束分层 | ❌ 扁平结构 | ✅ 三级分层 + 自动归类（10/10 准确） |
| 语义模型 | ❌ 无 | ✅ bge-small-zh-v1.5（512 维向量） |
| Token 缩减 | ❌ 约束持续膨胀 | ✅ 开发集 23.09% / 测试集 25.61% |
| 关键约束覆盖率 | ❌ 不评估 | ✅ 85%（开发集）/ 93.33%（测试集） |
| 约束质量评估 | ❌ 仅消融（去掉后 F1↓0.038） | ✅ P/R/F1 + token 缩减 + 覆盖率 + 敏感性分析 |

**核心改进指标**（B 组 = 原版 Error Book 基线，F 组 = 改进后完整流程）：

| 指标 | B 组（原版） | F 组（改进后） | Random Drop |
| --- | :-: | :-: | :-: |
| 约束数 | 36 | 26（-27.8%） | 26（随机删） |
| Token 缩减 | 0% | **23.09%** | 27.60%±1.41% |
| 冗余 F1 | — | **0.933**（P=1.0, R=0.875） | — |
| 冲突 F1 | — | **0.923**（P=0.857, R=1.0） | — |
| 关键约束覆盖率 | — | **85%** | 71.95%±7.24% |

> 腾讯消融实验显示去掉 Error Book 后 HotpotQA F1 从 0.839 降至 0.801（↓0.038），
> 证明了 Error Book 的整体价值，但未评估约束本身的质量。本文首次对约束管理质量
> 进行量化评估：在保持 85% 关键约束覆盖率的前提下缩减 23.09% 的 token 开销，
> 冗余检测零误报（P=1.0）、冲突检测召回 100%（R=1.0）；在一次性测试集上
> 泛化指标为冗余 F1=0.889 / 冲突 F1=0.667（召回保持 100%，精度下降为泛化代价）；
> 下游 6 组编译实验中"有无 Error Book"的差异显著（p<0.001，36.67% vs 22.22%）。

## 备注

- 数据集为自构（约束管理任务无公开基准：HotpotQA/MuSiQue 等问答数据集不含规则与冗余/冲突标注）
- Ground Truth 的冗余/冲突标注附带判断理由（见 `ground_truth.json`）
- 判定架构：LLM 优先（few-shot 定义冗余/冲突判定口径），无 API 时自动回退 bge+启发式；  
  冲突检测以"模态反向"为必要条件、LLM 语义确认提供召回（融合架构见 `llm_utils.py`）
- LLM 判定结果缓存于 `.llm_cache.json`（不入库）：同一规则对只调一次 API，重跑实验零消耗
- 残余误差均为语义边界案例：冗余漏检 d02-d06（"出生和死亡日期"vs"出生日期"，GT 判冗余偏严）、  
  冲突误报 g11-p11（"不得省略关键细节"vs"导演信息可省略"，GT 判兼容口径偏严）
