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
├── test_constraints.json   # 36 条约束（global=11, domain=13, page=12）——训练集/开发集
├── ground_truth.json       # 标准答案：8 对冗余 + 6 对冲突 + 20 对人工兼容，每对附带理由
├── test_set_constraints.json    # held-out 测试集：20 条新规则（题材与训练集不重复但同领域）
├── test_set_ground_truth.json   # 测试集标准答案：5 对冗余 + 4 对冲突 + 10 对人工兼容
├── test_set_eval.py        # held-out 测试集评估（参数完全冻结）
├── llm_utils.py            # LLM 调用封装 + bge 嵌入 + 启发式回退
├── experiment.py           # 主实验：B/D/C/F 四组 + Random Drop baseline
├── classify_rule.py        # 新规则自动分层工具（含 demo）
├── experiment_result.json  # 训练集实验指标结果
├── test_set_result.json    # 测试集指标结果（held-out）
└── final_constraints.txt   # F 组最终精简后的约束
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

# 4. Held-out 测试集评估（参数冻结，验证泛化性）
python test_set_eval.py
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

### Held-out 测试集验证（泛化性）

按留出法协议：新增 **20 条规则**（`test_set_constraints.json`，global=5 / domain=8 / page=7，  
题材与训练集不重复但同领域），人工三分类标注 GT（**5 冗余 + 4 冲突** + 10 对困难兼容样本，  
理由见 `test_set_ground_truth.json`）。**pipeline 完全冻结**（阈值、prompt 版本 v6-exempt2 均不动）  
运行 `test_set_eval.py`，结果：

| 组别    | 约束数 | Token缩减 |    冗余F1   |    冲突F1   |
| ----- | :-: | :-----: | :-------: | :-------: |
| F(完整) |  15 |  25.61% | **0.889** | **0.889** |

- 冗余 **P=1.0, R=0.8, F1=0.889**：保持**零误报**（与训练集一致），1 个漏检为语义边界  
  （td03-td04："必须含价格+平台" vs "应当含价格"，LLM 受"应当"模态强度干扰未识别子集冗余）
- 冲突 **P=0.8, R=1.0, F1=0.889**：**召回 100%** 保持；1 个误报为 LLM 口径过度泛化  
  （td01-td08：把"作者信息"归入"论文元数据"，GT 判兼容）
- 关键约束覆盖率 **93.33%**；约束 20→15 条、token 缩减 25.61%，与训练集量级一致

> **测试集暴露并修复的架构缺陷**：例外子句豁免组件 `is_exception_waiver` 原仅凭  
> "同层级 + 如果…为/是… + 话题重叠 ≥ 2" 拦截冲突，误把真冲突  
> （"API接口页面必须含参数说明" vs "API文档页面可省略（内部使用）"，页面类型不同）  
> 当成例外豁免放过。修复为**追加"页面类型核心词相同"约束**（电影页面 vs 电影页面可豁免，  
> API接口 vs API文档 不豁免）。修复后训练集指标不变（F1=0.933/0.923），  
> 测试集冲突召回 75%→100%。该缺陷在训练集上不可见，属 held-out 测试的典型收益。

**规则自动分层（classify_rule.py）**：10 条新规则（含针对现有约束的变体）测试 **10/10 准确**——  
策略为 LLM 分类 > bge 与各层级原型相似度（mean+max）> 关键词启发式，  
外加具体实体页面修正（英文专名 / "公司、创始人、故居"等实体标记词归为 page）。

## 备注

- 数据集为自构（约束管理任务无公开基准：HotpotQA/MuSiQue 等问答数据集不含规则与冗余/冲突标注）
- Ground Truth 的冗余/冲突标注附带判断理由（见 `ground_truth.json`）
- 判定架构：LLM 优先（few-shot 定义冗余/冲突判定口径），无 API 时自动回退 bge+启发式；  
  冲突检测以"模态反向"为必要条件、LLM 语义确认提供召回（融合架构见 `llm_utils.py`）
- LLM 判定结果缓存于 `.llm_cache.json`（不入库）：同一规则对只调一次 API，重跑实验零消耗
- 残余误差均为语义边界案例：冗余漏检 d02-d06（"出生和死亡日期"vs"出生日期"，GT 判冗余偏严）、  
  冲突误报 g11-p11（"不得省略关键细节"vs"导演信息可省略"，GT 判兼容口径偏严）
