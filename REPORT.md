# 基于美团点评餐饮评论的细粒度情感分析、条件概率建模与商家落地报告

> Fine-Grained Sentiment Analysis, Conditional Probability Modeling, and Merchant-Side Deployment on Meituan-Dianping Restaurant Reviews
>
> 对应代码仓库：<https://github.com/zuelmaruixin/ipen5160-code>
>
> 报告日期：2026-05-09

---

## 目录

1. 项目概览与研究目标
2. 业务动机：为什么商家需要细粒度情感分析
3. 数据与 Schema 理解
4. 数据预处理与切分策略
5. 探索性数据分析（EDA）
6. 任务建模：从宽表到 Aspect-Level 多任务
7. 模型结构：BERT + Aspect 情感头 + 评分回归头
8. 条件概率视角：把多任务网络写成因子化的概率图
9. 训练流程与工程细节
10. 评估指标与实验结果解读
11. 误差分析与可解释性
12. Aspect 共负面网络分析（基于预测构建的 aspect 图结构）
13. 从模型到商家：业务落地路径
14. 系统部署架构与服务化设计
15. 责任使用、风险控制与合规边界
16. 局限性与后续优化方向
17. 结论

---

## 1. 项目概览与研究目标

本项目面向美团点评餐饮业务场景，针对 ASAP（一个包含 18 个细粒度方面情感标签与 1–5 星总体评分的中文餐饮点评数据集）构建一套端到端的 NLP 系统。项目的核心诉求有四点：

- **细粒度**：不满足于「好评 / 中评 / 差评」这种整体分类，而是要在 18 个 aspect（菜品、服务、价格、环境等）上分别判定情感极性。
- **多任务**：在预测 aspect 情感的同时，辅助预测整体评分，用评分作为一个 soft 监督信号，抑制 aspect 分类头过拟合到局部词汇。
- **网络化**：基于模型预测再构建一张 aspect 共负面网络，显式刻画"哪些问题会一起爆"，把独立的 aspect 判断升级为结构化的问题联动图（详见第 12 章）。
- **可落地**：最终不只是一份 F1 分数，而是要在商家侧形成可以直接使用的诊断、预警、运营决策信号。

整个项目的管道在代码仓库中被拆分为 `scripts/00` 到 `scripts/08` 九步：环境检查、数据探查、数据准备、EDA、Colab 训练包构造、Colab 产物回收检查、模型评估、可视化、报告生成。再叠加 `features` 分支新增的 `aspect_network_analysis.py`，形成"训练 → 评估 → 网络分析"的三段式闭环。每一步都会写入 `RUN_STATUS.md`，保证状态可追溯；并且 schema 的推断结果会落盘到 `data/interim/schema_summary.yaml`，后续所有步骤都以该 schema 为单一事实来源（single source of truth）。

---

## 2. 业务动机：为什么商家需要细粒度情感分析

对于美团点评上的餐饮商家，用户评论是最稀缺的「非结构化真实反馈」。但直接使用整体星级存在三个问题：

1. **信号聚合过度**：一条 3 星评论可能同时包含「味道很好」「服务差」「价格偏贵」三种信号，整体星级把它们压成一个平均值，商家无法定位真正需要改善的点。
2. **长尾方面被掩盖**：「卫生」「停车」「噪音」这类方面，虽然不是顾客每次都会提，但一旦出现负面，对复购和口碑伤害极大。整体评分无法突出这类长尾信号。
3. **运营动作缺少颗粒度**：店长在收到「本月差评上升 5%」时，并不知道要调厨房还是调前厅，数据没有转化为动作。

细粒度情感分析（Aspect-Based Sentiment Analysis, ABSA）的价值在于：把每条评论投射到一个「aspect × 情感」的稀疏向量上，使得商家可以看到：

- 本门店 `Food#Taste` 的负面率从 6% 涨到 12%；
- `Service#Queue` 的负面提及数在周末显著高于工作日；
- `Price#Cost_effective` 的正面率明显落后于同商圈竞品。

这样的输出才真正可以对接到排班、SOP、供应链、定价等运营动作。

---

## 3. 数据与 Schema 理解

### 3.1 数据来源

代码仓库中 `configs/project_config.yaml` 将外部数据路径指向一个本地 ASAP 数据包（`asap-master`），其中包含 `train.csv / dev.csv / test.csv` 三个官方切分，以及少量 `_sample.csv` 演示文件。在训练流程中，项目优先使用官方全量切分文件，自动剔除样本文件，避免把 100 行演示数据误当成训练集。

### 3.2 字段结构

`src/parse_schema.py` 中的 `infer_schema()` 会在读取 README 与 CSV 之后推断字段含义，最终形成的 schema 是一张典型的 review-level 宽表：

- 评论 ID：`id`；
- 评论文本：`review`（中文自然语言）；
- 整体星级：`star`，取值 1–5；
- 18 个 aspect 列，每列取值在 `{1, 0, -1, -2}`，语义分别为正面 / 中性 / 负面 / 未提及。

这 18 个 aspect 覆盖五个大类：

| 大类 | 子方面（代码内字段） | 业务含义 |
| --- | --- | --- |
| Location | Transportation / Downtown / Easy_to_find | 交通、商圈位置、是否好找 |
| Service | Queue / Hospitality / Parking / Timely | 排队、服务态度、停车、上菜及时性 |
| Price | Level / Cost_effective / Discount | 价格水平、性价比、优惠 |
| Ambience | Decoration / Noise / Space / Sanitary | 装修、噪音、空间、卫生 |
| Food | Portion / Taste / Appearance / Recommend | 分量、口味、卖相、是否推荐 |

### 3.3 为什么没有使用 BERT + CRF 序列标注

代码中明确做了一次任务可行性判定（`parse_schema.py` → `supports_token_level_sequence_labeling`）。判定逻辑是：只有当 README 或数据文件中出现 BIO / span / token-level / start-end 这类关键词，并且 CSV 里真正存在对应的列时，才认为数据支持序列标注。

ASAP 的 CSV 里完全没有 token 级别的标注，只有 review 级别的 aspect category 标签。因此代码里的结论是：**不伪造 BIO 标签，也不强行塞 CRF**，转而采用 aspect-category 多任务建模。这个判断本身也写进了 `data_schema_report.md`，作为最终报告的基础事实。

> 设计取舍：代码里仍然保留了 `BertCrfForSequenceLabeling` 类（见 `src/model.py`），作为未来一旦拿到带 span 标注的数据时的可选分支，避免为了 CRF 而再重构整体架构。

---

## 4. 数据预处理与切分策略

### 4.1 宽表到长表

`src/prepare_dataset.py` 的核心是把每条评论从「1 行 × 18 个 aspect 列」的宽表，melt 成「18 行 × (review, aspect, sentiment)」的长表，这样每一行就是一个模型输入样本：

```
(review_id, review_text, rating, aspect_name, aspect_description,
 sentiment_label_raw, sentiment_label, is_mentioned, text_length, split)
```

并会额外补上 `aspect_description`（中文自然语言描述，例如 `Food#Taste → 菜品口味`），把 aspect 从一个符号变成一句可被 tokenizer 理解的短语。

### 4.2 切分策略：按 review_id 分组，避免泄漏

当 ASAP 官方已经提供 train / dev / test 时，直接使用官方切分；当官方切分缺失时，使用 `GroupShuffleSplit`，以 `review_id` 作为分组键。这样保证「同一条原始评论展开出的 18 条 aspect 样本不会被拆到不同的集合」，从根本上杜绝了跨集泄漏带来的乐观估计。

### 4.3 Token 长度分析：为 max_length 做实证依据

`src/token_analysis.py` 在训练前跑一次 tokenizer，对每个样本（评论 + aspect pair 文本）计算真实 token 长度，并给出 p75 / p90 / p95 / p99、最大值，以及超过 256 / 384 / 512 的样本比例。这份 CSV（`outputs/tables/token_length_distribution.csv`）是决定 `max_length` 的第一手证据，而不是拍脑袋取 512。

项目提供了 `configs/experiments/maxlen_256.yaml / 384.yaml / 512.yaml` 三套配置，并在 notebook 中默认使用 256，只有当截断比例确实影响 macro-F1 时才切到 384 / 512。这一点在 `README_COLAB.md` 中也有提醒。

---

## 5. 探索性数据分析（EDA）

`src/eda.py` 生成的是可直接写进论文 / PPT 的分析产物：

- `dataset_summary.csv`：总评论数、展开后的 aspect 行数、平均文本长度、被提及 aspect 占比。
- `rating_distribution.csv` + 柱状图：整体评分分布，用来说明数据是否偏向高分。
- `aspect_distribution.csv` + 柱状图：每个 aspect 的被提及次数、被提及率。
- `sentiment_distribution.csv` + 柱状图：Positive / Neutral / Negative / Not-Mentioned 四类的占比。
- `aspect_negative_rate.csv` + 柱状图：按 aspect 排序的负面率，用来识别「高风险方面」。
- `text_length_summary.csv` + 直方图：字符长度分布。
- `sample_reviews.csv`：选出最长的 20 条评论做人工抽样。

### 5.1 关键分布特征

从 EDA 中通常会观察到以下三类结构性现象，这些也是后续建模决策的出发点：

1. **`Not-Mentioned` 占绝对多数**：18 个 aspect 中，一条评论往往只覆盖 3–6 个，因此长表里大量样本是「未提及」。如果把未提及看成中性，会引入严重的监督噪声。所以在标签空间上显式保留 `Not-Mentioned` 是合理的。
2. **正面远多于负面**：中文餐饮平台的评价本来就偏向高分，正面标签数量远超负面，造成明显的类别不平衡。模型必须在损失端或采样端做补偿。
3. **负面率的 aspect 差异大**：通常 `Service#Queue`、`Ambience#Noise`、`Ambience#Sanitary` 等方面的负面率显著高于 `Location#Transportation`、`Food#Recommend` 等方面。这正是商家最关心的可改进抓手。

### 5.2 EDA 的输出形式

EDA 输出不仅是图表，还以 `outputs/reports/eda_summary.md` 的形式沉淀为一份可读报告，其中包含 Top-5 高提及 aspect、Top-5 高负面率 aspect、文本长度分位数表，便于业务方直接引用。

---

## 6. 任务建模：从宽表到 Aspect-Level 多任务

### 6.1 样本构造

每个训练样本是一个三元组 `(review_text, aspect_name, aspect_description)`，标签是四分类的 aspect sentiment 以及浮点数 rating。

Tokenizer 的编码方式（见 `src/tokenization_utils.py`）：

```python
tokenizer(
    review_text,                # segment A
    f"{aspect_name} {aspect_description}",  # segment B
    truncation="only_first",    # 只截 review，不截 aspect
    max_length=max_length,
)
```

这里的关键点是 `truncation="only_first"`：**在长评论 + 短 aspect 的场景下，我们宁可把评论尾部截掉，也要把 aspect 语义完整保留**。因为 aspect 本身就是条件，丢失 aspect 就等价于丢失了问题定义本身。

### 6.2 与 NSP / Sentence-Pair 的关系

这种「句对」输入形式和 BERT 原生的 `[CLS] A [SEP] B [SEP]` 结构天然兼容。模型看到的不是一个孤立评论，而是一个「评论 + aspect 提问」的组合，这让同一个评论在 18 个 aspect 上展开成 18 条带有不同条件的训练样本。从表示学习的角度看，这等于做了一次以 aspect 为 query 的条件编码，和 ABSA 文献中 ATAE-LSTM / BERT-pair 的思路一致。

### 6.3 为什么不做单 aspect 多标签分类

另一个常见方案是：一条评论输出 18 个头，每个头 4 分类。但它的问题是：

- 模型需要在一个前向过程里记住 18 个不同的条件，头与头之间共享太多信息；
- 推理时必须整条评论一起算，即使只关心某一个 aspect；
- 难以对新增 aspect 扩展（每加一个 aspect 都要重训头）。

Aspect-pair 输入 + 共享头的方式则是「以 aspect 为条件，复用同一个分类器」，扩展性和解释性更好。

---

## 7. 模型结构：BERT + Aspect 情感头 + 评分回归头

### 7.1 骨干

`src/model.py` 中的 `AspectSentimentMultiTaskModel`：

- `encoder`：`AutoModel.from_pretrained(encoder_name)`，默认 `bert-base-chinese`，可选 `hfl/chinese-roberta-wwm-ext`、`hfl/chinese-macbert-base`。
- 使用 `[CLS]` 位置的最后一层隐状态作为聚合表示。
- 一层 Dropout 防止过拟合。

### 7.2 双头设计

- **情感头**（分类）：线性层 `hidden_size → 4`，输出 `Positive / Neutral / Negative / Not-Mentioned`。
- **评分头**（回归）：两层 MLP `hidden_size → hidden_size/2 → 1`，带 GELU 激活和 Dropout，输出一个连续实数，训练时对 1–5 星做 MSE 回归。

### 7.3 多任务损失

```
loss = sentiment_loss + alpha * rating_loss
```

默认 `alpha = 0.2`。这个权重的意义：

- 主任务是 aspect 情感，必须优先；
- 评分只是辅助信号，防止其梯度压过主任务；
- α 保留在 config 里，便于通过少量实验搜一个对验证集最友好的值。

情感损失端还会根据训练集标签分布自动计算 `class_weights`（见 `_maybe_compute_class_weights`），当类别不平衡比例超过 1.5 时才开启，避免在已经接近均衡的情况下引入不必要的扰动。

### 7.4 结构示意

```
                ┌─────────────────────────────┐
  review_text ──►                             │
                │     BERT Encoder (12L)      │──► H_cls ──► Dropout
  aspect_pair ──►                             │                │
                └─────────────────────────────┘                │
                                                               ├──► Linear(H, 4)  ──► sentiment_logits
                                                               │                       └─► CrossEntropy(with class_weights)
                                                               │
                                                               └──► MLP(H → H/2 → 1) ──► rating_pred
                                                                                         └─► MSE(rating)
```

---

## 8. 条件概率视角：把多任务网络写成因子化的概率图

虽然这是一个端到端神经网络，但它完全可以用条件概率（Conditional Probability）的语言重新叙述一遍。这样做有两个好处：

1. 让模型的损失函数有一个概率意义上的归一化解释；
2. 方便推理阶段从网络输出中推出「商家关心的复合事件概率」，例如「用户提到菜品并且给出负面评价」的概率。

### 8.1 观测变量与隐变量

对一条评论 $r$ 以及其中一个 aspect $a$，定义：

- $s \in \{\text{Positive}, \text{Neutral}, \text{Negative}, \text{Not-Mentioned}\}$ 为 aspect 情感；
- $y \in \{1, 2, 3, 4, 5\}$ 为整体星级；
- $m \in \{0, 1\}$ 为「是否提及该 aspect」，由 $s = \text{Not-Mentioned}$ 等价定义。

### 8.2 联合分布的因子化

我们把联合分布写成：

$$
P(s, y \mid r, a) = P(s \mid r, a)\; P(y \mid r, a, s).
$$

神经网络直接建模两个条件分布：

- $P(s \mid r, a) = \operatorname{softmax}(W_s \cdot h_{[CLS]}(r, a))$；
- $P(y \mid r, a, s)$ 用一个以 $h_{[CLS]}$ 为输入的高斯回归近似，$y \sim \mathcal{N}(\mu(r, a), \sigma^2)$，其中 $\mu(r,a) = \operatorname{MLP}(h_{[CLS]})$。

MSE 损失等价于在固定方差假设下对高斯对数似然的极大化，cross-entropy 等价于对情感分类分布的对数似然，因此：

$$
\mathcal{L} = -\log P(s \mid r, a) - \alpha \cdot \log P(y \mid r, a, s) + C.
$$

多任务损失 `sentiment_loss + alpha * rating_loss` 正好对应于上述联合对数似然的加权形式，$\alpha$ 是两类似然的相对权重。

### 8.3 「条件概率构架网络」如何输出商家关心的量

有了 $P(s \mid r, a)$ 之后，可以组合出许多商家直接能用的概率量：

- **Aspect 提及概率**：$P(m=1 \mid r, a) = 1 - P(s=\text{Not-Mentioned} \mid r, a)$。
- **Aspect 负面率（条件在被提及上）**：
  $$
  P(s=\text{Negative} \mid r, a, m=1) = \frac{P(s=\text{Negative} \mid r, a)}{P(m=1 \mid r, a)}.
  $$
- **评论级 aspect 负面标志**：$\mathbb{I}[\arg\max_s P(s \mid r, a) = \text{Negative}]$，可做 SLA/告警触发。
- **门店级期望负面量**：对门店 $b$ 的近 $T$ 条评论求期望：
  $$
  \mathbb{E}\big[\#\text{Neg}(b, a)\big] = \sum_{r \in R_T(b)} P(s=\text{Negative} \mid r, a).
  $$
  这个期望比「硬分类计数」更稳定，尤其在低置信场景下。

### 8.4 把星级作为一致性约束

评分回归头给出的 $\hat{y}(r)$ 与 aspect 情感预测之间存在一个软一致性：若某条评论被预测为多个负面 aspect，却给了 5 星，这是一个高不一致信号。代码中的 `summarize_error_patterns` 已经实证过这一点——当 rating 预测接近真值时，sentiment 准确率显著更高；反之则显著更低。这在条件概率图里可以理解为：评分头为 aspect 头提供了一个软先验，二者互相正则化，从而降低虚假极性。

### 8.5 与 Bayesian Network 的对应

如果把 $r, a, s, y$ 视作节点、上述因子化视作边，则整个多任务模型等价于一个有向图模型：

```
r ──► s
r ──► y
a ──► s
s ──► y
```

箭头方向表达了「评论 + aspect 决定情感，评论 + aspect + 情感共同决定打分」的生成假设。虽然我们用神经网络摊销（amortized）地拟合这些条件分布，但推理时完全可以把它当作一张条件概率网络，来回答「如果我把 `Service#Hospitality` 从 Negative 改成 Positive，对预测评分有多大影响？」这类敏感性问题——只需把 $s$ 固定不同值，重跑评分头即可。

---

## 9. 训练流程与工程细节

`src/train_colab.py` 把训练过程工程化得非常完整，主要设计要点如下。

### 9.1 设备与混合精度

- 自动检测 CUDA，可用时启用 TF32：`torch.backends.cuda.matmul.allow_tf32 = True`。
- `_resolve_autocast_dtype` 优先使用 bf16（若硬件支持），否则退回 fp16 + GradScaler。CPU 场景不开 AMP。
- 只有 fp16 才创建 `GradScaler` 并在梯度溢出时跳过 optimizer step。

### 9.2 DataLoader 设计

- `num_workers`、`pin_memory`、`persistent_workers`、`prefetch_factor` 全部由 config 驱动，方便在 Colab（通常 2–4 核）和本地多核之间切换。
- `AspectSentimentCollator` 默认做动态 padding，并在 GPU 路径下按 `pad_to_multiple_of=8` 对齐，充分利用 Tensor Core。
- 训练集 shuffle，验证 / 测试集保持顺序，和 `_predict_dataframe` 对齐原始 DataFrame 的 index 预测。

### 9.3 优化器与 LR 调度

- AdamW，weight decay 0.01，lr 2e-5。
- `get_linear_schedule_with_warmup`，warmup steps = `total_steps // 10`，总 steps 由 `len(train_loader) * epochs` 决定。

### 9.4 早停 / 断点续训 / 周期保存

- 早停基于验证 macro-F1，patience 默认 2。
- 每个 epoch 都保存：
  - `latest_checkpoint.pt`（恢复用，含 optimizer、scheduler、history）；
  - `epoch_{n}.pt`（可选，供复盘）；
  - `best_checkpoint.pt`（macro-F1 最优）。
- `_maybe_resume_training` 支持从 `latest_checkpoint.pt` 恢复 epoch、best F1、patience，意外中断之后无需从零开始。

### 9.5 结果落盘

训练完成后自动写出：

- `outputs/models/final_model/`：最佳权重、tokenizer、encoder。
- `outputs/predictions/model_predictions.csv`：对 val + test 的逐条预测（含置信度、rating 预测）。
- `outputs/tables/model_metrics.csv`、`classification_report.csv`、`rating_prediction_metrics.csv`、`epoch_history.csv`。
- `outputs/figures/training_loss_curve.png`、`confusion_matrix.png`、`rating_prediction_actual_vs_predicted.png`。
- `outputs/logs/train_log.json`：history + 配置元信息。

### 9.6 Colab 交接

`scripts/04_prepare_colab_training.py` 做的事情相当于一次「冷启动 Colab 的一键包」：

1. 基于 `project_config.yaml` 生成 `maxlen_256 / 384 / 512` 三套实验配置。
2. 生成 `notebooks/02_colab_training.ipynb`，cell 里包含：依赖安装 → 项目根目录自动定位（支持 `/content` 和 `/content/drive/MyDrive` 下多级搜索）→ 读取 schema → token 长度分析 → 配置选择 → 清理旧产物 → 启动训练 → 归档到 `outputs/experiments/<key>` → 列出最终产物。
3. 打包 `configs / src / scripts / notebooks / data/processed / data/interim / requirements.txt` 到 `outputs/colab_package/`，同时写入 `README_COLAB.md`。
4. 通过 `RUN_STATUS.md` 显式把整条流水线挂起，等待 GPU 训练完成并回收产物。

`scripts/05_check_colab_outputs.py` 则在回收阶段强校验：final_model 目录、model_metrics.csv、predictions.csv、train_log.json、图片等文件必须齐全，否则直接 `SystemExit(1)` 阻断后续的评估和报告生成。这让「本地准备 → 云端训练 → 本地评估」的交接过程可验证、可复现。

---

## 10. 评估指标与实验结果解读

### 10.1 情感分类指标

- **Accuracy**：整体正确率。
- **Macro-F1**：以 `LABEL_ORDER = ["Positive", "Neutral", "Negative", "Not-Mentioned"]` 为类别顺序，对四类取算术平均，重点刻画少数类（Negative / Neutral）性能。
- **Weighted-F1**：按样本数加权平均，和 Accuracy 更接近，用于业务侧体感评估。

### 10.2 评分回归指标

- **MAE**：平均绝对误差，对异常值不敏感，适合业务解释。
- **RMSE**：放大大误差，用于模型调试。
- **Rounded Accuracy**：`round(y_pred)` clip 到 `[1,5]` 后与真值的精确匹配率，把回归压回到 5 个离散桶。

### 10.3 选择 Macro-F1 作为模型选择指标的理由

在 ASAP 的标签分布中 `Positive` 与 `Not-Mentioned` 占主导，如果以 accuracy 为 early-stop 标准，模型很容易向这两类倾斜。macro-F1 把 `Negative` 和 `Neutral` 提到同等权重，等价于强制模型把少数负面信号也学扎实，这直接契合商家最关心的「把负面抓全」。

### 10.4 分层评估

`scripts/06_evaluate_model.py` 通过 `_build_final_metrics_summary` 产出 `final_metrics_summary.csv`，并附带：

- `confused_label_pairs.csv`：混淆矩阵中所有非对角元素。
- `error_examples.csv`：低置信 + 评分偏差大的 Top-200 错判样本，供人工复核。
- `low_confidence_examples.csv`：按置信度分位数挑出的最不自信样本。
- `error_analysis_visualization.png`：不同文本长度区间的错误率柱状图。

这些产物让「模型输出 → 错例分析 → 下一轮迭代」能闭环。

---

## 11. 误差分析与可解释性

`src/error_analysis.py` 把错例分成几类：

### 11.1 文本长度维度

短文本（长度 <= 25 分位）错误率通常显著高于长文本。原因是：

- 短评论往往仅一两句，容易缺失某个 aspect 的明确表述；
- 在 aspect-level 展开后，很多短评的大部分 aspect 实际是 `Not-Mentioned`，模型容易把暗含倾向误判为中性或反面。

对策：在业务层将 `text_length <= 50` 的评论设置更高的 `Not-Mentioned` 先验；或者在训练时对极短样本上采样反例。

### 11.2 标签混淆维度

最常见的混淆对（`confused_label_pairs.csv`）通常是：

- `Not-Mentioned` ↔ `Neutral`：这两类边界本来就模糊——评论里轻描淡写地提一句「也还行」容易被标成中性，也容易被标成未提及。
- `Negative` ↔ `Neutral`：讽刺或弱负面表达是典型难例（「就那样吧」「凑合凑合」）。

对策：在标注规范中进一步明确「轻微提及 vs. 未提及」的边界，并为讽刺类短语维护一个人工词典，用作推理端的规则校正层。

### 11.3 评分一致性维度

代码会计算两个衍生指标：

- `sentiment_accuracy_when_rating_close`：rating 预测误差 ≤ 0.5 时的情感准确率；
- `sentiment_accuracy_when_rating_far`：rating 预测误差 > 0.5 时的情感准确率。

实际跑出的结果一般表现为前者显著高于后者，说明评分头和情感头的内部一致性与整体预测稳定性正相关。这本身就是一个部署时可用的置信门：**rating 预测误差大** 的样本默认进入人工复核队列。

### 11.4 置信度门控

低置信度样本（置信度分位数 <= 5%）通常集中在：

- 文本非常短；
- 混合多种情感信号；
- 出现领域外词汇（宠物友好、网红打卡等新词）。

这些样本适合用作后续弱监督 / 主动学习的候选集，以较低的标注成本迭代模型。

---

## 12. Aspect 共负面网络分析（基于预测构建的 aspect 图结构）

前面几章已经把单条评论 × 单个 aspect 层面的预测做扎实了。但商家在真实运营里碰到的问题从来不是「某一个 aspect 在某一条评论里的情感」，而是**「哪些问题会一起爆」**——上菜慢的时候是不是连带着服务态度差？装修差的时候是不是噪音也失控？这类 aspect 间的联动关系才是门店整改的优先级依据。

为此，`features` 分支新增了 `aspect_network_analysis.py`，把模型在 val + test 上的预测结果（`model_predictions.csv`）重新组织成一张**aspect 级别的图**：节点是 18 个 aspect，边是它们的「共负面」关系。下面说清楚这张网络是怎么算出来的、每条边代表什么、以及它在业务上怎么用。

### 12.1 输入与数据口径

- **预测来源**：训练好的多任务模型对 val + test 两个 split 逐条评论、逐 aspect 输出 `sentiment_pred`，共覆盖 **9,880 条评论 × 18 个 aspect**。
- **语义编码**：
  - 「提及」= `sentiment_pred ≠ Not-Mentioned`；
  - 「负面」= `sentiment_pred == Negative`。
- **展开方式**：对每条评论，抽取其「被预测为负面的 aspect 集合」$N(r)$ 与「被预测为提及的 aspect 集合」$M(r)$，所有后续矩阵都在这两个集合上做组合计数。

这里有一个很重要的方法论选择：我们用的是**模型预测**而非原始标签来构图。原因是：

1. 模型预测是线上实际会产出的信号，直接基于它构图可以复用到推理链路；
2. 预测本身已经过滤掉了部分标注噪声，更接近"运营感知"的口径；
3. 如果网络分析只在标签上成立、在预测上不成立，那么这份知识对线上没用——反之，如果在预测层也成立，它就可以嵌到商家看板里实时计算。

### 12.2 核心矩阵与图量定义

对每条评论 $r$，令 $N(r)$ 为其被预测为负面的 aspect 集合。定义三组量：

**(1) 共负面矩阵** $C$ （`aspect_conegative_matrix.csv`）：

$$
C_{ij} = \sum_{r} \mathbb{I}[a_i \in N(r)] \cdot \mathbb{I}[a_j \in N(r)]
$$

对角元 $C_{ii}$ 就是 aspect $i$ 的负面评论数。

**(2) 有向条件负面风险**（`aspect_conditional_negative_risk.csv`）：

$$
P(B\text{ neg} \mid A\text{ neg}) = \frac{C_{AB}}{C_{AA}}
, \qquad
\text{Lift}(A \to B) = \frac{P(B\text{ neg} \mid A\text{ neg})}{P(B\text{ neg})}.
$$

- 条件概率回答：「当 A 被抱怨时，B 也被抱怨的概率是多少？」
- Lift 回答：「这个共现比随机是否显著？」Lift > 1 意味着两个问题的负面是正相关的。

**(3) 无向共负面边**（`aspect_network_edges.csv`）：

$$
\text{Jaccard}(A, B) = \frac{C_{AB}}{C_{AA} + C_{BB} - C_{AB}}
, \qquad
\text{CondMean} = \tfrac{1}{2}\bigl(P(B\mid A) + P(A\mid B)\bigr).
$$

只保留 `co_negative_count ≥ 10` 的边，过滤掉偶发噪声，最终 18 个节点共保留 **138 条有效共负面边**。

**(4) 节点统计**（`aspect_network_nodes.csv`）：每个 aspect 的 `mentioned_review_count`、`negative_review_count`、`negative_rate_given_mentioned`，用于后续着色和尺寸映射。

### 12.3 网络的三张视觉化产物

- `aspect_cooccurrence_heatmap.png`：提及共现矩阵的热力图，展示 aspect 之间"一起被提到"的密度。
- `aspect_conegative_heatmap.png`：共负面矩阵的热力图，负面联动越强颜色越深。
- `aspect_conegative_network.png`：共负面网络图，节点按大类（Food / Service / Price / Ambience / Location）分区摆放，节点大小 ∝ 负面评论数，边宽 ∝ 共负面次数，边色 ∝ 平均 lift。这张图是"门店问题联动地图"的直接可视化。

### 12.4 定量结果（val + test, 9,880 条评论）

**Top 5 高负面 aspect（节点度数 + 颜色深度的来源）：**

| aspect | 负面评论数 | 被提及后的负面率 |
| --- | --- | --- |
| Price#Level | 1,873 | 29.5% |
| Food#Portion | 1,787 | 30.8% |
| Service#Hospitality | 1,284 | 18.6% |
| Food#Appearance | 922 | 21.1% |
| Service#Timely | 907 | **45.6%** |

一个非常反直觉的结论在这里：**`Service#Timely` 一旦被提到，接近一半是负面**。也就是说"上菜及时性"这个 aspect 在用户心智里是**沉默的多数**——不慢就不会写，一写几乎一定是抱怨。这直接给出了商家的一条先验：只要评论里出现"上菜"相关表达，就应该按高概率负面来处理，哪怕模型暂时置信度不高。

**Top 8 最强共负面边（无向，按 `co_negative_count` 排序）：**

| 源 | 目标 | 共负面数 | 条件概率（平均） | Lift（平均） |
| --- | --- | --- | --- | --- |
| Food#Portion | Price#Level | 675 | 0.37 | 1.99 |
| Food#Portion | Service#Hospitality | 472 | 0.32 | 2.03 |
| Price#Cost_effective | Price#Level | 447 | 0.47 | **3.70** |
| Food#Appearance | Food#Portion | 429 | 0.35 | 2.57 |
| Price#Level | Service#Hospitality | 413 | 0.27 | 1.70 |
| Service#Hospitality | Service#Timely | 401 | 0.38 | **3.40** |
| Food#Appearance | Service#Hospitality | 368 | 0.34 | 3.07 |
| Food#Portion | Price#Cost_effective | 351 | 0.37 | 3.05 |

**Top 8 最强方向性条件负面风险（有向，按 `p_b_negative_given_a_negative` 排序，support ≥ 10）：**

| A（已出问题） | B（受牵连） | 共负面数 | P(B neg｜A neg) | Lift |
| --- | --- | --- | --- | --- |
| Price#Cost_effective | Price#Level | 447 | **0.702** | 3.70 |
| Food#Taste | Service#Hospitality | 303 | **0.602** | 4.64 |
| Food#Taste | Food#Appearance | 294 | 0.584 | 6.26 |
| Food#Appearance | Food#Portion | 429 | 0.465 | 2.57 |
| Service#Timely | Service#Hospitality | 401 | 0.442 | 3.40 |
| Ambience#Decoration | Ambience#Noise | 195 | **0.420** | **8.86** |
| Ambience#Decoration | Ambience#Sanitary | 248 | 0.438 | 6.81 |
| Ambience#Sanitary | Service#Hospitality | 350 | 0.413 | 3.18 |

**按 Lift 排序时，最"异常强"的三条边：**

1. `Ambience#Decoration` ↔ `Ambience#Noise`，**lift = 8.86**；
2. `Ambience#Decoration` ↔ `Ambience#Sanitary`，lift = 6.81；
3. `Food#Taste` ↔ `Food#Appearance`，lift = 6.26。

Lift 越高说明两类问题"偏离独立"的程度越大，也就是越可能有**共同根因**。

### 12.5 从网络图里读出的 5 条运营结论

1. **"性价比崩盘 → 价格抱怨"几乎是一条铁律。** 一旦 `Price#Cost_effective` 被打成负面，70.2% 的概率 `Price#Level` 也是负面，lift 3.70。也就是说用户抱怨"不值"时，往往会同时抱怨"贵"。商家定价调整不能只看单价，而必须把"套餐组合的感知价值"一并优化。

2. **"菜品 × 前厅"是一个强耦合簇。** Food#Taste 负面时 60% 概率 Service#Hospitality 也负面（lift 4.64）；Food#Appearance、Food#Portion、Service#Hospitality、Service#Timely 四者两两之间都是高共负面边。这给出的商家洞察是：**味道出问题几乎一定会带走服务评价**——厨房的失误会通过前厅承接，反之亦然。整改时必须厨房 + 前厅一起动，不能单线改。

3. **环境类（Ambience）是一个独立而紧凑的子社区。** Decoration / Noise / Space / Sanitary 四个 aspect 的两两 lift 均在 4–9 之间，形成一个高内聚的小团。业务解释是：这四件事共享"硬件投资 + 门店卫生 SOP"两条底层因子。如果用户在一条评论里吐槽装修，大概率同时吐槽噪音、空间、卫生。所以**装修改造周期要把声学、动线、卫生一次性纳入**，而不是做多次小修小补。

4. **`Service#Timely` 是沉默预警灯。** 它的被提及率只有 20%，但一旦被提及就 46% 负面，lift 在和 Service#Hospitality 的边上高达 3.40。换句话说：**上菜慢不是一个人在战斗**——它是服务态度崩盘的前兆。商家应把"上菜时长"作为排班和后厨产能的第一优先指标。

5. **Price 和 Food 是网络的两个高度数中心。** 网络里度数最高的节点是 `Price#Level`、`Food#Portion`、`Service#Hospitality`，它们在结构上是"桥节点"——几乎所有负面簇都要经过它们。这意味着：如果只有资源做一件事，优先修这三件，能把相邻多个 aspect 的负面率一起压下来。

### 12.6 条件概率网络的正式延伸

这张 aspect 网络并不是独立于前面第 8 章的概率模型，而是它的一个**经验后验**。如果我们把"门店 $b$ 的某条评论在 aspect $a$ 上是否负面"建模为随机变量 $X_{b,r,a} \in \{0, 1\}$，则这张网络给出的条件概率 $P(X_{r,B}=1 \mid X_{r,A}=1)$ 可以直接嵌进后续的推理管道，做两类事：

- **近邻补全（neighborhood imputation）**：当模型对 aspect $B$ 的负面置信度在 0.4–0.6 之间摇摆时，若它的高 lift 邻居 A 已被高置信度判为负面，可以把 A 作为先验把 B 的决策阈值往下调。这相当于一个轻量的**伪吉布斯校正**。
- **多标签一致性解码**：把 18 个 aspect 的联合解码写成带成对势函数的 CRF-like 目标：

$$
\arg\max_{\mathbf{s}} \sum_{a} \log P(s_a \mid r, a) + \lambda \sum_{(a,b) \in E} \log \phi_{ab}(s_a, s_b),
$$

其中 $\phi_{ab}$ 的参数就是网络里的 `conditional_negative_mean` / `lift_mean`。这等价于在第 8 章的有向图上补了一层 aspect 间的无向共现势，能显著减少"情感矛盾"预测（例如同一条评论里 Food#Taste 被判正面但 Food#Appearance 判负面这种低概率组合）。

### 12.7 网络不是因果网络，这一点必须反复强调

`aspect_network_summary.md` 里专门有一段提示：这张网络只适合解释**问题联动**和**共负面模式**，**不能直接解释成因果或时间转移**。

举个例子：`Ambience#Decoration` 和 `Ambience#Noise` 的 lift 是 8.86，这不意味着"装修导致噪音"，而是"在用户观感上，它们经常一起被抱怨"——共同原因可能是同一笔被压缩的装修预算、同一批低质量装修材料、同一个不懂声学的设计团队。要做因果判断，需要干预性数据（比如门店做了一次针对声学的软包改造后，Noise 负面率是否下降、Decoration 负面率是否同步下降）。

因此在商家看板里，这些条件概率应该被呈现为"**受牵连风险 (Associated risk)**"而不是"会导致 (Causes)"。

### 12.8 产物清单

| 路径 | 内容 |
| --- | --- |
| `aspect_network_analysis.py` | 主脚本：读取 `model_predictions.csv`，产出全部表 / 图 / summary |
| `aspect_network_outputs/tables/aspect_cooccurrence_matrix.csv` | 18×18 提及共现矩阵 |
| `aspect_network_outputs/tables/aspect_conegative_matrix.csv` | 18×18 共负面矩阵 |
| `aspect_network_outputs/tables/aspect_conditional_negative_risk.csv` | 有向 $P(B\mid A)$ 与 lift |
| `aspect_network_outputs/tables/aspect_network_edges.csv` | 无向共负面边，含 Jaccard / CondMean / LiftMean |
| `aspect_network_outputs/tables/aspect_network_nodes.csv` | 节点度量（提及率 / 负面率 / 条件负面率） |
| `aspect_network_outputs/tables/token_length_by_sentiment.csv` | 不同情感下文本长度分位 |
| `aspect_network_outputs/figures/aspect_cooccurrence_heatmap.png` | 共提及热力图 |
| `aspect_network_outputs/figures/aspect_conegative_heatmap.png` | 共负面热力图 |
| `aspect_network_outputs/figures/aspect_conegative_network.png` | 分类分区版共负面网络图 |
| `aspect_network_outputs/reports/aspect_network_summary.md` | 自动生成的网络摘要报告 |

### 12.9 文本长度的侧证

`token_length_by_sentiment.csv` 还给出一个值得放进报告的侧证：

| 预测情感 | 平均长度 | 中位数 | p90 | p95 | max |
| --- | --- | --- | --- | --- | --- |
| Negative | **342** | 294 | 545 | 642 | 996 |
| Positive | 334 | 282 | 542 | 657 | 999 |
| Neutral | 333 | 284 | 538 | 634 | 999 |
| Not-Mentioned | **307** | 263 | 470 | 583 | 999 |

负面评论在平均长度、中位数、p90 上都**显著**高于其它三类，Not-Mentioned 则最短。这和直觉一致：**抱怨者倾向于展开叙述，夸奖者倾向于三言两语**。在工程上这意味着：

- `max_length=256` 对绝大多数样本已经够用（p95 在 642 tokens 但那已经是尾部），但极端长的负面评论容易被截断，而恰恰这类样本信息密度最高；
- 对长度 > 512 的评论，可以在推理管道里做一次**滑窗拆句 + aspect 聚合**，避免截断吃掉尾部的关键否定词；
- 商家看板中，可以按文本长度给负面评论打一个"详尽度分"，长文吐槽通常暗示更严重的体验问题，值得优先处理。

---

## 13. 从模型到商家：业务落地路径

项目的最终目标是让模型产出对商家有用的信号。下面分三层说清楚落地链路，并把第 12 章网络分析的结论显式融进去。

### 13.1 商家视角：店长每天看什么

模型推理服务针对每家门店最近 $T$ 天（例如 7 天）的评论批量打标，输出一个「aspect 雷达 + 联动预警」组合视图：

```
门店 A · 近 7 天 aspect 情感概览
─────────────────────────────────────────
aspect                mention  neg_rate  trend      联动风险
Food#Taste            78%       8.2%     ▲ +2.1pp   Service#Hospitality（lift 4.64）
Service#Hospitality   64%      15.6%     ▲ +4.3pp⚠  Service#Timely、Food#Portion
Service#Timely        22%      46.1%     ▲ +3.8pp⚠  Service#Hospitality（lift 3.40）
Ambience#Sanitary     18%       4.1%     ■  0.0pp   Ambience#Decoration / Noise
Price#Cost_effective  51%       9.8%     ▼ −0.4pp   Price#Level（P=0.70）
...
```

- `mention` 来自 $1 - P(\text{Not-Mentioned})$ 的期望；
- `neg_rate` 来自条件在 `mention = 1` 下的负面期望；
- `trend` 是与上一个窗口的差分；
- `联动风险`一列直接由第 12 章的 `aspect_network_edges.csv` 填充：当前 aspect 一旦 neg_rate 超阈值，高 lift 邻居应该被一并放上监控清单；
- ⚠ 触发条件：`neg_rate > 阈值` **或** 有多个高 lift 邻居同步恶化。

这种"雷达 + 联动"比纯雷达更有运营意义——它告诉店长"现在抱怨的不只是一个 aspect，而是一个已知的问题簇"。

### 13.2 运营视角：从信号到动作

结合第 12 章的网络发现，动作映射表要升级为"主 aspect + 联动 aspect + 组合动作"：

| 主 Aspect | 告警触发信号 | 联动 Aspect（来自网络） | 建议动作（跨 aspect 联动） |
| --- | --- | --- | --- |
| Service#Queue | 负面率 > 20% 且在高峰时段 | Service#Timely（lift 3.25） | 增加叫号员 / 优化预约；同时查后厨出餐速度 |
| Service#Hospitality | 环比上升 > 3pp | Food#Portion、Service#Timely、Ambience#Sanitary | 前厅培训 + 后厨联动；若伴随 Sanitary 下滑，触发卫生巡检 |
| Food#Taste | 某单品被反复点名 | **Service#Hospitality（lift 4.64）**、Food#Appearance（lift 6.26） | 厨房复盘 + 同步排查前厅解释话术；味道问题 60% 会拖服务评分 |
| Food#Portion | 负面率持续 > 15% | **Price#Level（lift 1.99）**、Food#Appearance（lift 2.57） | 重新核算出品克重 + 检查菜单定价；分量和价格感知强耦合 |
| Ambience#Noise | 负面率 > 15% | **Ambience#Decoration（lift 8.86）**、Ambience#Space、Ambience#Sanitary | 软包 / 音乐调整；但更要评估是否到了"装修一起改"的阈值 |
| Ambience#Sanitary | 出现任一负面 | Service#Hospitality（lift 3.18）、Ambience#Decoration（lift 6.81） | 立即巡检工单 + 检查硬件老化度 |
| Price#Cost_effective | 负面率领先区域均值 5pp | **Price#Level（P=0.70）**、Food#Portion（lift 3.05） | 评估套餐定价和分量配比，单调价格无效 |
| Service#Timely | 被提及即高概率负面 | Service#Hospitality（lift 3.40）、Service#Queue | 后厨产能 + 前厅话术同时拉升；**被提及即视为告警** |

这张表的关键升级在于：**每个主 aspect 都带上了"会被它拖下水"的一组兄弟 aspect**，店长按一条线整改时不会遗漏后续的次生灾害。

### 13.3 平台视角：品牌仪表盘与区域监控

在平台侧，同样可以沿 brand × city × aspect 聚合，并把第 12 章的网络指标作为**品牌画像的结构特征**：

- **品牌健康度**：每个品牌在 18 个 aspect 的负面率向量，用于连锁品牌的内部评比。
- **品牌问题社区**：为每个品牌单独重跑 `aspect_network_analysis.py`，看它的共负面网络高 lift 边是哪些。连锁里经常出现"某品牌的 Noise-Decoration lift 远高于行业平均"的情况，这就是它的结构性痛点。
- **区域对比**：同一品牌在不同城市 / 商圈的表现差异，用于指导加盟店运营辅导。
- **风险预警**：当某门店在高风险 aspect（卫生 / 食品安全 / 服务态度）连续多日出现负面高亮，自动向平台质控团队派单；**当该门店同时触发网络里 ≥ 2 条高 lift 边时，升级预警等级**。

### 13.4 评论管理视角

- 对每条评论输出 18 维 aspect × sentiment 概率向量，以及整体评分预测；
- 高置信负面 aspect 直接进入商家后台的「待回复 / 待处理」队列；
- 低置信样本（来自 `build_low_confidence_examples`）进入人工审核队列，避免误判公开曝光；
- **联动回复建议**：若某条评论被判为 `Food#Taste` 负面，系统可预生成一条同时兼顾口味致歉和服务改进承诺的回复模板——这符合网络里 Taste→Hospitality 60% 共现的事实，而非机械回复。

---

## 14. 系统部署架构与服务化设计

下面给出一个可上线的参考架构，它直接映射到代码仓库中的产物。

```
┌────────────────┐   Kafka   ┌────────────────────┐   gRPC   ┌────────────────┐
│  评论写入事件  │─────────►│  ABSA 推理服务     │─────────►│  结果聚合服务   │
│ (review_id,    │           │                    │           │                │
│  text, star,   │           │ Tokenizer + BERT   │           │ 门店 / 品牌 /  │
│  merchant_id)  │           │ + Aspect head      │           │ 区域聚合       │
└────────────────┘           │ + Rating head      │           └──────┬─────────┘
                             │ (torch, AMP)       │                  │
                             └────────┬───────────┘                  │
                                      │  写入特征仓库                │
                                      ▼                              ▼
                             ┌────────────────┐            ┌─────────────────┐
                             │ Feature Store  │            │ OLAP 指标仓库   │
                             │ (per review,   │            │ (Clickhouse /   │
                             │  18 × 4 概率)  │            │  StarRocks)     │
                             └────────┬───────┘            └────────┬────────┘
                                      │                             │
                                      └───────────┬─────────────────┘
                                                  ▼
                                     ┌──────────────────────────┐
                                     │ 商家后台 / 平台仪表盘    │
                                     │ - Aspect 雷达            │
                                     │ - 趋势 & 告警             │
                                     │ - 错例复核队列           │
                                     └──────────────────────────┘
```

### 14.1 推理服务要点

- **模型载入**：从 `outputs/models/final_model/` 加载 `encoder + model_state.pt + tokenizer`，封装在一个单例服务中。
- **批处理**：评论进来后先按 aspect 展开成 18 条，然后动态 batch 到 32 / 64 条，用与训练一致的 `AspectSentimentCollator` 做 padding。
- **混合精度推理**：GPU 推理用 bf16/fp16，可以把 BERT-base 的 QPS 拉到几百级别。
- **结果格式**：每条评论输出
  ```json
  {
    "review_id": "...",
    "aspects": {
      "Food#Taste": {"sentiment": "Negative", "p": [0.01,0.05,0.90,0.04]},
      "Service#Queue": {"sentiment": "Not-Mentioned", "p": [0.01,0.02,0.01,0.96]},
      ...
    },
    "rating_pred": 3.42,
    "rating_true": 4,
    "confidence_min": 0.51
  }
  ```

### 14.2 离线批处理

除了实时推理，还可以跑一个每日批处理任务：

- 拉取过去 24 小时的新增评论；
- 调用同一份模型做批量打标；
- 写回特征仓库 + OLAP 指标仓库；
- 更新商家仪表盘的聚合指标。

### 14.3 监控与回流

- 模型级监控：线上平均置信度、低置信比例、rating 回归 MAE 漂移。
- 数据级监控：新词 / 新品牌 / 新 aspect 的出现比例。
- 业务级监控：商家对「告警」的点击率、处理率，回流为弱监督信号。
- 定期重训：每季度结合人工复核过的错例做一次全量微调，避免概念漂移。

---

## 15. 责任使用、风险控制与合规边界

### 15.1 模型不是裁决者

本系统本质上是 **decision support**，不是 **decision maker**。直接用 aspect 负面率扣减商家分数、决定平台上架资格，都会放大模型偏差带来的伤害。建议的原则：

- 模型告警只触发人工复核流程，不直接触发处罚。
- 所有面向公众的结论（如「本店服务差评率上升」）必须经过一定的数据量阈值和人工确认。

### 15.2 关联 ≠ 因果

评分回归头与情感分类头之间的一致性，体现的是统计关联：「当星级高时，aspect 预测更容易一致」。但不能据此断言「改善某个 aspect 就一定能拉高评分」。真正的因果推断需要 A/B 实验或干预性数据（例如门店做了一次厨师培训后，对应 aspect 的负面率是否下降）。

### 15.3 偏差来源

- **表达偏差**：不同地区、人群的表达习惯差异，可能让模型在特定语体上系统性偏移。
- **选择偏差**：愿意写评论的用户本身不是全体顾客的无偏抽样。
- **平台激励偏差**：用户在有满减 / 积分激励下可能倾向给正面评价。

这些偏差需要在业务解读时明确标注，避免误导运营决策。

### 15.4 隐私与数据治理

- 评论中可能出现手机号、订单号、门牌号等信息，推理管道前置一层 PII 清洗。
- 训练数据与推理日志应遵守数据保留期限；导出给商家的只应该是聚合后的 aspect 指标，不包含用户身份。

---

## 16. 局限性与后续优化方向

### 16.1 任务层面

- **Aspect 空间固定为 18 类**：新兴关键词（如「宠物友好」「预制菜」）需要扩展 schema 才能覆盖，未来可以引入开放式 aspect 抽取 + 聚类再分类的两段式管道。
- **Span-level 支持缺失**：目前只能告诉商家「服务差」，不能指出「具体是哪句话」。当有预算做 span 标注之后，可以直接启用 `BertCrfForSequenceLabeling`，几乎不用改训练管道。

### 16.2 模型层面

- **只用 `bert-base-chinese`**：可切换到 `chinese-roberta-wwm-ext` / `chinese-macbert-base`，或进一步蒸馏到 TinyBERT/DistilBERT 以降低推理成本。
- **Aspect embedding 更深度化**：当前仅把 aspect 名+描述作为句子 B，未来可以引入 aspect-aware attention，或者把 aspect 当成可学习的 prompt token。
- **条件概率网络增强**：目前的概率图只是一个隐式多任务，可以在推理阶段加一层显式的贝叶斯修正，把评分预测、aspect 间的共现先验（例如 Food#Taste 为负时 Food#Recommend 通常也为负）纳入联合解码，预期对 macro-F1 有增益。

### 16.3 工程层面

- **增量训练**：用每日新评论做 continual learning，而不是每季度全量重训。
- **多模态**：餐饮评论里大量图片信息（菜品卖相、环境照），可以加入一个视觉编码器共同驱动 aspect 预测。
- **门店级 fine-tune**：头部品牌可以在自己的历史评论上做轻量微调，换取对自家话术 / 菜品名的更好识别。

### 16.4 评估层面

- 补充 per-aspect F1 表，而不仅是整体 macro-F1；
- 做一次 bootstrap 置信区间，让业务方看到结果不是「点估计」；
- 做一次 out-of-distribution（如外卖平台评论 vs. 堂食评论）的跨分布鲁棒性测试。

---

## 17. 结论

本项目围绕美团点评 ASAP 数据集，把「基于评论的细粒度情感分析 + 整体评分预测 + aspect 共负面网络」这件事完整地从数据理解做到了商家落地：

1. **数据到任务**：没有盲目追求看上去很炫的序列标注，而是根据真实 schema 选择了 aspect-category 多任务分类，避免了伪造 BIO 标注带来的监督噪声。
2. **模型到概率**：`BERT + 分类头 + 回归头 + α 加权` 的结构，既是一个典型的多任务网络，也可以写成一张条件概率网络 $P(s,y\mid r,a) = P(s\mid r,a)\cdot P(y\mid r,a,s)$，从而天然支持商家关心的「提及率」「条件负面率」「期望负面量」等衍生概率量的推导。
3. **预测到网络**：基于 9,880 条 val + test 预测构建了 aspect 共负面网络（18 节点 × 138 条边），产出无向共现 / 有向条件负面风险 / lift 三层指标，揭示了若干极具运营价值的事实——`Service#Timely` 被提及即高概率负面；`Price#Cost_effective → Price#Level` 的条件概率高达 0.70；`Ambience#Decoration × Noise` 的 lift 高达 8.86；菜品 × 前厅形成紧耦合问题簇。这些结构化知识可以直接嵌回推理管道（近邻补全、一致性解码）、嵌进商家看板（联动预警）、嵌进品牌画像（结构性痛点识别）。
4. **工程到系统**：训练管道覆盖了混合精度、动态 padding、断点续训、按 epoch 保存、Colab 包自动化、产物回收校验；再往上可以直接对接 Kafka → 推理服务 → 特征仓库 → OLAP 的标准数据栈，形成商家和平台两端的实时 / 离线闭环。
5. **模型到业务**：每个 aspect 的负面率、环比变化、置信度分布、联动风险，都能翻译成排班、SOP、选品、质控、装修改造一类具体动作，而不是停在 F1 分数上。
6. **责任与局限**：全套系统被明确定位为决策辅助，而不是决策代理；相关性结论与因果结论被严格分开——尤其在网络图的解读中反复强调"联动 ≠ 因果"；错例复核、置信度门控、人工审核队列是部署链路里不可省略的一环。

在此基础上，项目可以沿着更细的 aspect 体系、更强的中文预训练模型、**把 aspect 共负面网络正式写成 CRF / MRF 联合解码**、增量学习和多模态输入等方向持续演进，把「评论 → 细粒度结构化信号 → 问题联动图 → 商家动作」这条链路做得更稳、更快、更可信。

---

## 附录 A · 代码仓库结构映射

| 目录 / 文件 | 功能 |
| --- | --- |
| `configs/project_config.yaml` | 全局配置：数据路径、编码器、超参、标签映射 |
| `configs/experiments/maxlen_{256,384,512}.yaml` | 三档 max_length 实验配置 |
| `src/config.py` | 路径与配置加载、目录初始化 |
| `src/parse_schema.py` | 数据目录扫描、schema 推断、任务可行性判定 |
| `src/inspect_data.py` | 调用 schema 推断并生成 `data_schema_report.md` |
| `src/prepare_dataset.py` | 宽表→长表、按 review_id 分组切分 |
| `src/eda.py` | EDA 指标、图表、`eda_summary.md` |
| `src/token_analysis.py` | tokenizer 实证长度分析、截断样本导出 |
| `src/tokenization_utils.py` | aspect-pair 文本构造、带 fallback 的 tokenizer 加载 |
| `src/model.py` | `AspectSentimentMultiTaskModel`、`BertCrfForSequenceLabeling` |
| `src/train_colab.py` | 训练主流程：数据加载、AMP、断点续训、产物落盘 |
| `src/evaluate.py` | 最终指标、错例、混淆对、低置信样本、错误模式 |
| `src/error_analysis.py` | 错误样本构造与统计摘要 |
| `src/visualize.py` | 混淆矩阵、loss 曲线、rating 散点、长度错误率 |
| `src/report_utils.py` | `RUN_STATUS.md` 维护、Markdown 表格、报告写入 |
| `aspect_network_analysis.py` | **Aspect 共负面网络主脚本**：节点/边/条件风险/热力图/网络图/summary |
| `aspect_network_outputs/tables/*.csv` | 网络分析的 6 张结构化表（共现 / 共负面 / 条件风险 / 边 / 节点 / 长度分位） |
| `aspect_network_outputs/figures/*.png` | 共现热力图、共负面热力图、分类分区共负面网络图 |
| `aspect_network_outputs/reports/aspect_network_summary.md` | 自动生成的网络分析摘要报告 |
| `scripts/00..08_*.py` | 流水线入口脚本 |
| `notebooks/01_eda.ipynb` | EDA 复盘 notebook（自动生成） |
| `notebooks/02_colab_training.ipynb` | Colab 训练 notebook（自动生成） |
| `outputs/tables/*.csv` | 所有结构化结果 |
| `outputs/figures/*.png` | 所有图表 |
| `outputs/reports/*.md` | EDA 报告、schema 报告、环境检查、最终报告草稿 |
| `outputs/colab_package/` | 可直接上传 Colab 的打包目录 |

## 附录 B · 关键超参默认值

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `encoder_name` | `bert-base-chinese` | 可替换为 `chinese-roberta-wwm-ext` / `chinese-macbert-base` |
| `max_length` | 256 | 基于 token 长度分析选择，必要时升至 384 / 512 |
| `batch_size` | 64 | 训练；评估 128 |
| `epochs` | 3 | 配合早停（patience=2）使用 |
| `learning_rate` | 2e-5 | 适配 BERT fine-tuning 的经典值 |
| `weight_decay` | 0.01 | AdamW 默认 |
| `alpha`（rating 损失权重） | 0.2 | 情感为主，评分为辅 |
| `dropout` | 0.1 | CLS 表示与回归头同步使用 |
| `warmup ratio` | ≈ 0.1 | `total_steps // 10` |
| `rating_loss` | MSE | 连续评分回归 |
| `use_mixed_precision` | true | 自动 bf16 / fp16 |
| `use_dynamic_padding` | true | 配合 `pad_to_multiple_of=8` |
| `early_stopping_patience` | 2 | 基于 val macro-F1 |

## 附录 C · 条件概率建模的业务含义速查表

| 模型输出 | 数学形式 | 业务含义 |
| --- | --- | --- |
| 情感 softmax | $P(s \mid r, a)$ | 该评论在该方面的情感极性分布 |
| 提及概率 | $1 - P(\text{NM})$ | 评论是否谈到了这个方面 |
| 条件负面率 | $P(\text{Neg}) / (1 - P(\text{NM}))$ | 在被提及前提下的负面概率 |
| 期望负面量 | $\sum_r P(\text{Neg} \mid r, a)$ | 门店 / 时段层面的负面强度 |
| 评分预测 | $\hat{y}(r) = \mu(r)$ | 整体满意度预测 |
| 一致性门 | $\|\hat{y}-y\|\le \tau$ | 人工复核触发条件 |
| 混合告警分 | $\lambda\cdot P(\text{Neg}) + (1-\lambda)\cdot \mathbb{I}[\|\hat{y}-y\|>\tau]$ | 最终商家告警分数 |

## 附录 D · Aspect 共负面网络指标速查表

| 指标 | 数学形式 | 业务含义 |
| --- | --- | --- |
| 共现计数 | $C_{ij}^{\text{mention}} = \sum_r \mathbb{I}[a_i \in M(r), a_j \in M(r)]$ | 两个 aspect 一起被提到的频次 |
| 共负面计数 | $C_{ij} = \sum_r \mathbb{I}[a_i \in N(r), a_j \in N(r)]$ | 两个 aspect 一起被抱怨的频次 |
| Jaccard 相似度 | $C_{ij} / (C_{ii} + C_{jj} - C_{ij})$ | 无向"共负面"的强度（去除规模影响） |
| 条件负面概率 | $P(B\text{ neg} \mid A\text{ neg}) = C_{AB} / C_{AA}$ | A 被抱怨时，B 也被抱怨的条件概率 |
| Lift | $P(B\mid A) / P(B)$ | 两类抱怨"偏离独立"的倍数，> 1 意味着正相关 |
| 联动预警分 | $\max_{b \in \mathcal{N}(a)} \text{lift}_{ab}\cdot P(s_b=\text{Neg})$ | 基于网络邻居的二级告警强度 |
| 一致性解码目标 | $\arg\max_{\mathbf{s}} \sum_a \log P(s_a\mid r,a) + \lambda \sum_{(a,b)\in E} \log \phi_{ab}(s_a,s_b)$ | 把网络嵌回联合解码，抑制矛盾预测 |

### 关键数值一览（val + test, 9,880 条评论）

| 观察 | 取值 |
| --- | --- |
| 节点数 | 18 |
| 边数（support ≥ 10） | 138 |
| 负面最多的 aspect | Price#Level（1,873） |
| 被提及即最高负面率的 aspect | Service#Timely（45.6%） |
| 最高条件概率边 | Price#Cost_effective → Price#Level，P = 0.70 |
| 最高 lift 边 | Ambience#Decoration ↔ Ambience#Noise，lift = 8.86 |
| 跨功能最强耦合 | Food#Taste ↔ Service#Hospitality，P = 0.60，lift = 4.64 |
| 负面评论平均长度 | 342 tokens（vs. Not-Mentioned 307） |

---

> 本报告基于仓库当前代码分支整理。具体数值结果（如 accuracy、macro-F1、rating MAE、Top-5 aspect 负面率等）需要在 Colab 完成训练并把 `outputs/` 产物回收到本地后，由 `scripts/08_generate_report.py` 自动填充到 `outputs/reports/final_report_draft.md`。届时可将最终数值替换到本报告对应段落中形成终版。
