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

| 步骤 | 技术 | 说明 |
|------|------|------|
| 三级分层 | LLM / bge 相似度 / 关键词 | 新规则自动归入 global/domain/page |
| 去冗余 | AgglomerativeClustering + LLM 验证 | 相似规则聚类成簇，簇内两两验证，每组保留最完整的一条 |
| 冲突消解 | 相似度初筛 + LLM/模态词精判 | 检出"必须 vs 省略"矛盾对，按优先级删低层级约束 |

## 目录结构

```
.
├── generate_dataset.py     # 数据集生成器：36 条三级约束 + 完整 Ground Truth 标注
├── test_constraints.json   # 36 条约束（global=11, domain=13, page=12）
├── ground_truth.json       # 标准答案：8 对冗余 + 6 对冲突 + 理由
├── llm_utils.py            # LLM 调用封装 + bge 嵌入 + 启发式回退
├── experiment.py           # 主实验：B/D/C/F 四组 + Random Drop baseline
├── classify_rule.py        # 新规则自动分层工具（含 demo）
├── experiment_result.json  # 实验指标结果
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
```

bge 模型加载顺序：本地 `./models/` → HuggingFace 在线。首次运行需先下载模型
（国内可用 ModelScope：`modelscope download --model BAAI/bge-small-zh-v1.5`）。

### 接入大模型（推荐）

`llm_utils.py` 支持 OpenAI 兼容 API，配置后去冗余/冲突检测/分层均优先使用 LLM 精判：

```bash
export LLM_API_KEY=your_key
export LLM_BASE_URL=https://api.deepseek.com/v1   # 默认
export LLM_MODEL=deepseek-chat
python experiment.py
```

未配置 API 时自动回退到 bge 语义相似度 + 模态词/话题重叠启发式。

**判定缓存**：LLM 判定结果自动落盘到 `.llm_cache.json`（已 gitignore），
同一规则对只调用一次 API，之后重跑实验直接读缓存、零消耗；
不同模型（LLM_MODEL）的判定互不混淆，删除该文件即可强制重判。

## 实验设计

控制变量法，4 组对比 + 1 个随机 baseline：

| 组别 | 处理 | 消融角色 |
|------|------|---------|
| B (Baseline) | 原始约束，不处理 | 基准（= 原版 Error Book） |
| D (Dedup-only) | 仅去冗余 | 证明去冗余组件的独立贡献 |
| C (Conflict-only) | 仅冲突消解 | 证明冲突消解组件的独立贡献 |
| F (Full) | 去冗余 + 冲突消解 | 完整方法（= 改进后 Error Book） |
| R (Random Drop) | 随机保留与 F 相同数量约束 ×100 次 | 证明 F 的缩减是"聪明删"而非"随机删" |

### 评估指标

- **Token 缩减率**：喂给 LLM 的 prompt 缩短比例（解决提示词溢出）
- **约束缩减率**：约束条数减少比例（解决约束累积）
- **Redundancy P/R/F1**：冗余检测的准确率/召回率/F1（对照 ground truth 8 对冗余）
- **Conflict P/R/F1**：冲突检测的准确率/召回率/F1（对照 ground truth 6 对冲突）
- **关键约束覆盖率**：GT 冗余/冲突涉及的约束信息是否保留（对比 Random Drop）

### 当前结果（bge 语义模型 + 启发式回退，未配 API）

| 组别 | 约束数 | Token | Token缩减 | 冗余F1 | 冲突F1 |
|------|:---:|:---:|:---:|:---:|:---:|
| B(原始) | 36 | 771 | 0% | - | - |
| D(去冗余) | 29 | 634 | 17.77% | **0.933** | - |
| C(消冲突) | 34 | 724 | 6.10% | - | **0.800** |
| F(完整) | 27 | 587 | 23.87% | 0.933 | 0.800 |
| R(随机) | 27 | - | 24.94%±1.40% | - | - |

- 冗余检测 **P=1.0, R=0.875**：无一次误报
- 冲突检测 **P=1.0, R=0.667**：检出的全部正确；漏检的是需上下位词知识（"媒体⊇电影"）的对，接入 LLM 后可解决
- F 组关键约束覆盖率 **90%** vs Random Drop **74.4%**：证明 F 的删减保留核心信息

## 备注

- 数据集为自构（约束管理任务无公开基准：HotpotQA/MuSiQue 等问答数据集不含规则与冗余/冲突标注）
- Ground Truth 的冗余/冲突标注附带判断理由（见 `ground_truth.json`）
- 接入 LLM 后（`llm_utils.py` 的 `check_redundant`/`check_conflict`/`classify_level` 均有 LLM 分支）
  漏检部分可被语义判断覆盖，P/R/F1 预计进一步提升
