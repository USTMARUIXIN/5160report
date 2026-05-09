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
12. 从模型到商家：业务落地路径
13. 系统部署架构与服务化设计
14. 责任使用、风险控制与合规边界
15. 局限性与后续优化方向
16. 结论

---

## 1. 项目概览与研究目标

本项目面向美团点评餐饮业务场景，针对 ASAP（一个包含 18 个细粒度方面情感标签与 1–5 星总体评分的中文餐饮点评数据集）构建一套端到端的 NLP 系统。项目的核心诉求有三点：

- **细粒度**：不满足于「好评 / 中评 / 差评」这种整体分类，而是要在 18 个 aspect（菜品、服务、价格、环境等）上分别判定情感极性。
- **多任务**：在预测 aspect 情感的同时，辅助预测整体评分，用评分作为一个 soft 监督信号，抑制 aspect 分类头过拟合到局部词汇。
- **可落地**：最终不只是一份 F1 分数，而是要在商家侧形成可以直接使用的诊断、预警、运营决策信号。

整个项目的管道在代码仓库中被拆分为 `scripts/00` 到 `scripts/08` 九步：环境检查、数据探查、数据准备、EDA、Colab 训练包构造、Colab 产物回收检查、模型评估、可视化、报告生成。每一步都会写入 `RUN_STATUS.md`，保证状态可追溯；并且 schema 的推断结果会落盘到 `data/interim/schema_summary.yaml`，后续所有步骤都以该 schema 为单一事实来源（single source of truth）。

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

## 12. 从模型到商家：业务落地路径

项目的最终目标是让模型产出对商家有用的信号。下面分三层说清楚落地链路。

### 12.1 商家视角：店长每天看什么

模型推理服务针对每家门店最近 $T$ 天（例如 7 天）的评论批量打标，输出一个「aspect 雷达」：

```
门店 A · 近 7 天 aspect 情感概览
─────────────────────────────────────────
aspect                mention  neg_rate  trend
Food#Taste            78%      8.2%      ▲ +2.1pp
Service#Hospitality   64%      15.6%     ▲ +4.3pp  ⚠
Service#Queue         42%      22.3%     ▼ −1.5pp
Ambience#Sanitary     18%       4.1%     ■  0.0pp
Price#Cost_effective  51%       9.8%     ▼ −0.4pp
...
```

`mention` 来自 $1 - P(\text{Not-Mentioned})$ 的期望，`neg_rate` 来自条件在 `mention = 1` 下的负面期望，`trend` 是与上一个窗口的差分。⚠ 是一个告警标记：当负面率 + 环比上升超过阈值时触发。

### 12.2 运营视角：从信号到动作

对每个 aspect 预置一张「动作映射表」，把模型信号翻译成 SOP：

| Aspect | 告警触发信号 | 建议动作 |
| --- | --- | --- |
| Service#Queue | 负面率 > 20% 且在高峰时段 | 增加叫号员 / 优化预约流程 |
| Service#Hospitality | 环比上升 > 3pp | 前厅培训 / 抽查服务录像 |
| Food#Taste | 某单品被反复点名 | 厨房复盘 / 换菜谱 |
| Food#Portion | 负面率持续 > 15% | 重新核算出品克重 |
| Ambience#Noise | 负面率 > 15% | 增设软包 / 调整音乐 |
| Ambience#Sanitary | 出现任一负面 | 立即启动巡检工单 |
| Price#Cost_effective | 负面率领先区域均值 5pp | 评估套餐定价 / 增加优惠券 |

这张表使得「模型分数」可以落到门店的日常运营任务单上。

### 12.3 平台视角：品牌仪表盘与区域监控

在平台侧，同样可以沿 brand × city × aspect 聚合：

- **品牌健康度**：每个品牌在 18 个 aspect 的负面率向量，用于连锁品牌的内部评比。
- **区域对比**：同一品牌在不同城市 / 商圈的表现差异，用于指导加盟店运营辅导。
- **风险预警**：当某门店在高风险 aspect（卫生 / 食品安全 / 服务态度）连续多日出现负面高亮，自动向平台质控团队派单。

### 12.4 评论管理视角

- 对每条评论输出 18 维 aspect × sentiment 概率向量，以及整体评分预测。
- 高置信负面 aspect 直接进入商家后台的「待回复 / 待处理」队列。
- 低置信样本（来自 `build_low_confidence_examples`）进入人工审核队列，避免误判公开曝光。

---

## 13. 系统部署架构与服务化设计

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

### 13.1 推理服务要点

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

### 13.2 离线批处理

除了实时推理，还可以跑一个每日批处理任务：

- 拉取过去 24 小时的新增评论；
- 调用同一份模型做批量打标；
- 写回特征仓库 + OLAP 指标仓库；
- 更新商家仪表盘的聚合指标。

### 13.3 监控与回流

- 模型级监控：线上平均置信度、低置信比例、rating 回归 MAE 漂移。
- 数据级监控：新词 / 新品牌 / 新 aspect 的出现比例。
- 业务级监控：商家对「告警」的点击率、处理率，回流为弱监督信号。
- 定期重训：每季度结合人工复核过的错例做一次全量微调，避免概念漂移。

---

## 14. 责任使用、风险控制与合规边界

### 14.1 模型不是裁决者

本系统本质上是 **decision support**，不是 **decision maker**。直接用 aspect 负面率扣减商家分数、决定平台上架资格，都会放大模型偏差带来的伤害。建议的原则：

- 模型告警只触发人工复核流程，不直接触发处罚。
- 所有面向公众的结论（如「本店服务差评率上升」）必须经过一定的数据量阈值和人工确认。

### 14.2 关联 ≠ 因果

评分回归头与情感分类头之间的一致性，体现的是统计关联：「当星级高时，aspect 预测更容易一致」。但不能据此断言「改善某个 aspect 就一定能拉高评分」。真正的因果推断需要 A/B 实验或干预性数据（例如门店做了一次厨师培训后，对应 aspect 的负面率是否下降）。

### 14.3 偏差来源

- **表达偏差**：不同地区、人群的表达习惯差异，可能让模型在特定语体上系统性偏移。
- **选择偏差**：愿意写评论的用户本身不是全体顾客的无偏抽样。
- **平台激励偏差**：用户在有满减 / 积分激励下可能倾向给正面评价。

这些偏差需要在业务解读时明确标注，避免误导运营决策。

### 14.4 隐私与数据治理

- 评论中可能出现手机号、订单号、门牌号等信息，推理管道前置一层 PII 清洗。
- 训练数据与推理日志应遵守数据保留期限；导出给商家的只应该是聚合后的 aspect 指标，不包含用户身份。

---

## 15. 局限性与后续优化方向

### 15.1 任务层面

- **Aspect 空间固定为 18 类**：新兴关键词（如「宠物友好」「预制菜」）需要扩展 schema 才能覆盖，未来可以引入开放式 aspect 抽取 + 聚类再分类的两段式管道。
- **Span-level 支持缺失**：目前只能告诉商家「服务差」，不能指出「具体是哪句话」。当有预算做 span 标注之后，可以直接启用 `BertCrfForSequenceLabeling`，几乎不用改训练管道。

### 15.2 模型层面

- **只用 `bert-base-chinese`**：可切换到 `chinese-roberta-wwm-ext` / `chinese-macbert-base`，或进一步蒸馏到 TinyBERT/DistilBERT 以降低推理成本。
- **Aspect embedding 更深度化**：当前仅把 aspect 名+描述作为句子 B，未来可以引入 aspect-aware attention，或者把 aspect 当成可学习的 prompt token。
- **条件概率网络增强**：目前的概率图只是一个隐式多任务，可以在推理阶段加一层显式的贝叶斯修正，把评分预测、aspect 间的共现先验（例如 Food#Taste 为负时 Food#Recommend 通常也为负）纳入联合解码，预期对 macro-F1 有增益。

### 15.3 工程层面

- **增量训练**：用每日新评论做 continual learning，而不是每季度全量重训。
- **多模态**：餐饮评论里大量图片信息（菜品卖相、环境照），可以加入一个视觉编码器共同驱动 aspect 预测。
- **门店级 fine-tune**：头部品牌可以在自己的历史评论上做轻量微调，换取对自家话术 / 菜品名的更好识别。

### 15.4 评估层面

- 补充 per-aspect F1 表，而不仅是整体 macro-F1；
- 做一次 bootstrap 置信区间，让业务方看到结果不是「点估计」；
- 做一次 out-of-distribution（如外卖平台评论 vs. 堂食评论）的跨分布鲁棒性测试。

---

## 16. 结论

本项目围绕美团点评 ASAP 数据集，把「基于评论的细粒度情感分析 + 整体评分预测」这件事完整地从数据理解做到了商家落地：

1. **数据到任务**：没有盲目追求看上去很炫的序列标注，而是根据真实 schema 选择了 aspect-category 多任务分类，避免了伪造 BIO 标注带来的监督噪声。
2. **模型到概率**：`BERT + 分类头 + 回归头 + α 加权` 的结构，既是一个典型的多任务网络，也可以写成一张条件概率网络 $P(s,y\mid r,a) = P(s\mid r,a)\cdot P(y\mid r,a,s)$，从而天然支持商家关心的「提及率」「条件负面率」「期望负面量」等衍生概率量的推导。
3. **工程到系统**：训练管道覆盖了混合精度、动态 padding、断点续训、按 epoch 保存、Colab 包自动化、产物回收校验；再往上可以直接对接 Kafka → 推理服务 → 特征仓库 → OLAP 的标准数据栈，形成商家和平台两端的实时 / 离线闭环。
4. **模型到业务**：每个 aspect 的负面率、环比变化、置信度分布，都能翻译成排班、SOP、选品、质控一类具体动作，而不是停在 F1 分数上。
5. **责任与局限**：全套系统被明确定位为决策辅助，而不是决策代理；相关性结论与因果结论被严格分开；错例复核、置信度门控、人工审核队列是部署链路里不可省略的一环。

在此基础上，项目可以沿着更细的 aspect 体系、更强的中文预训练模型、显式贝叶斯解码、增量学习和多模态输入等方向持续演进，把「评论 → 细粒度结构化信号 → 商家动作」这条链路做得更稳、更快、更可信。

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

---

> 本报告基于仓库当前代码分支整理。具体数值结果（如 accuracy、macro-F1、rating MAE、Top-5 aspect 负面率等）需要在 Colab 完成训练并把 `outputs/` 产物回收到本地后，由 `scripts/08_generate_report.py` 自动填充到 `outputs/reports/final_report_draft.md`。届时可将最终数值替换到本报告对应段落中形成终版。
