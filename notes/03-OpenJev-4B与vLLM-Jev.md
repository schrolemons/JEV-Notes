# 两项关键实现详读：OpenJev-4B与vLLM-Jev

OpenJev-4B回答的是“给定状态、问题和临时提供的候选，怎样直接得到一组概率”。vLLM-Jev回答的是“怎样把许多决策分支交给服务端排队、合批和复用缓存”。下面用同一项任务读两张图：一条工单描述重复扣费，程序要在三个处理部门中选一个。选项名称由本次请求提供。[OpenJev-4B模型卡](https://huggingface.co/shenjunhao/OpenJev-4B)｜[vLLM-Jev作者说明](https://github.com/mode-io/vllm-jev)

## 1　OpenJev-4B：在候选集合内比较，再输出概率

### 一个模型怎样接收数量可变的候选

[查看原图｜OpenJev作者绘制的推理架构，左侧是Qwen3.5文本主干，右侧是两层候选集合交互与共享打分头](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/assets/openjev-architecture.png)

**图1｜OpenJev作者原图。**左侧的三条分支共用一套模型权重，分别读取一个候选。右侧的绿色方框第一次把这道题的全部候选向量放在一起。图中的概率用于说明流程。原图可放大至4860×1700像素。[原图](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/assets/openjev-architecture.png)

| 环节 | 工单如何在模型中流动 |
|---|---|
| ①构造候选分支 | 状态S是工单原文，问题Q是分派要求，候选Oᵢ是部门名称及受理标准。程序将S、Q、Oᵢ分别分词，每个候选组成`S＋Q＋Oᵢ`一行。换一组部门就改变本题的候选集，共享权重保持相同。[序列化源码](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/decision/serializer.py) |
| ②用主干提取两个位置 | 发布权重采用Qwen3.5-4B的**文本主干**。32层按“三层线性注意力＋一层全注意力”重复8次，隐藏宽度为2560。读取问题末位置向量q和各候选末位置向量eᵢ；展开执行时，各候选行的问题末向量按题求均值。一个问题得到`[2560]`，K个候选得到`[K,2560]`。[主干配置](https://huggingface.co/shenjunhao/OpenJev-4B/blob/c02e46226549a64cc814716ad3b8e658ed977330/backbone/config.json)｜[端点提取](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/decision/pooling.py) |
| ③让候选相互参照 | q与eᵢ经不同线性层降到512维。每个候选投影都加上问题投影。K个结果一起进入两层Option Set Interactor（候选集合交互模块）。每层用8头自注意力和中间宽度2048的前馈网络；候选之间双向可见，只有补齐的空位被屏蔽。这里没有候选位置编码，因此交换两个完整候选时，理论上相应分数也随之交换，浮点运算可能引入微小差异。[模型配置](https://huggingface.co/shenjunhao/OpenJev-4B/blob/c02e46226549a64cc814716ad3b8e658ed977330/openjev_config.json)｜[集合交互源码](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/decision/set_interactor.py) |
| ④打分和返回 | 问题向量与每个交互后的候选向量各经一次共享映射，做点积并除以√512。系统以FP32在本题有效候选上做温度缩放与softmax，发布温度为1.0。Choice取概率最大项，Noul取“真”的概率，Score用等级序号从0起算概率加权平均。API的Choice支持1–255个选项，Score支持1–10档，还受输入长度限制。[打分头](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/decision/head.py)｜[推理说明](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/INFERENCE.md) |

**同一题内的候选会相互影响。**例如把第三个部门改成“专办重复扣费”，前两个部门即使文字未动，绿色模块也会重新比较三个候选，前两项的原始分数就可能变化。**同一请求内的不同问题**则独立打分。若程序另问工单是否紧急，紧急度问题与部门问题共享工单状态，各题分别进入自己的集合交互模块。区分这两个维度，可以读懂“分支独立编码”和“候选互相比较”如何同时成立。[集合交互](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/decision/set_interactor.py)｜[多题执行](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/prefix.py)

### 相同的输出头，两种主干执行方式

`expanded`是作者评测的参照路径。每个候选带齐S与Q做前向。`shared_prefix`先计算一次S，按题复制状态并处理Q，再从对应问题末端复制状态、分批处理Oᵢ；每个候选只读取自身未填充的末位置。全注意力层的键与值、线性注意力层的卷积与递归状态都参与分支复制。缓存仅在当前请求内有效；不同长度问题须按长度分组，候选尾部允许填充。Python类`DecisionEngine`的默认参数`auto`在后端支持时选共享路径；命令行示例`examples/infer.py`与作者HTTP服务器的默认参数均为`expanded`。原作者HTTP引擎用锁串行执行模型，单请求内部的分支批处理和跨请求连续合批是两件事。[引擎入口](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/engine.py)｜[缓存分支复制](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/qwen35/prefix_state.py)｜[运行说明](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/INFERENCE.md)

**长度限制与验证依据。**发布配置限定每个候选展开分支至多8,192词元、每题逻辑输入至多65,536词元；作者引擎对整项请求另设65,536逻辑词元的默认上限。超出上限会报错，序列化器不会静默截断。本次在作者提交上运行了6项序列化单测和5项接口映射单测，11项均通过。作者另有共享前缀单测，使用可变缓存的微型因果适配器验证复用与分支隔离；实际4B权重的概率一致性、显存和延迟需要真权重实验。[发布限制](https://huggingface.co/shenjunhao/OpenJev-4B/blob/c02e46226549a64cc814716ad3b8e658ed977330/openjev_config.json)｜[超限单测](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/tests/test_serializer.py)｜[前缀单测使用的适配器](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/tests/test_runtime_prefix.py)｜[命令行默认值](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/examples/infer.py)｜[服务默认值](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/server.py)

举例计算：假设序列化后S占100个词元、Q占10个词元，每个部门的名称和标准占5个词元。三候选展开后需处理`3×(100＋10＋5)＝345`个词元。按同一问题的前缀分支，逻辑输入量为`100＋10＋3×5＝125`个，少了220个重复词元。**这是按假设长度计算的共享机会**。实际执行词元数还计入填充，复制缓存也有成本；作者引擎的`reused_prefix_tokens`来自展开长度与逻辑长度之差，`executed_input_tokens`另行统计。真实延迟须单独计时。[计数实现](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/engine.py)

### 怎样训练候选概率

![OpenJev-4B两阶段训练工作图](figures/openjev-training.svg)

**图2｜按作者发布的训练流程重绘。**SFT让模型学会从临时选项中判断，第二阶段让模型利用多次抽样反馈调整整组概率。[训练指南](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/TRAINING.md)｜[OpenJevData-140k](https://huggingface.co/datasets/shenjunhao/OpenJevData-140k)

1. **监督微调。**100,345条上下文包含状态、问题、候选和目标。硬标签指定一个正确选项，软标签给出一组目标概率。模型对相同候选集合计算交叉熵，联合更新文本主干与集合决策头；两者默认学习率分别为4×10⁻⁶和4×10⁻⁵。[监督损失](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/training/supervised.py)｜[SFT配置](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/training/sft.json)
2. **采样有反馈的决策。**REINFORCE-Analysis使用46,393条RL上下文，再从SFT固定抽取25,086条回放，总计71,479条。每题按“90%当前策略＋10%均匀探索”有放回抽16个候选动作。反馈端持有隐藏结果，将每次抽到的候选与相应结果对照，只把0/1反馈给训练端。软标签样本可依目标分布产生不同隐藏结果。[数据准备与回放](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/TRAINING.md)｜[反馈环境](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/rlcd/environment.py)
3. **更新概率。**完整信息下，源码的参照目标混合候选概率的平方误差和交叉熵。实际训练直接计算只依赖预测概率的项，对依赖真实结果的项使用采样反馈、重要性校正及留一基线（用同组其余抽样作参照）。作者设置混合系数0.5，并以系数0.01约束当前策略与冻结SFT参考策略的偏离。25%是被抽回的SFT数据比例；回放题同样用RL目标。作者默认全局每批1,024题，公开数据规模对应98次SFT更新和70次RL更新。[目标定义](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/rlcd/objectives.py)｜[估计器](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/rlcd/reinforce.py)｜[训练配方](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/TRAINING.md)

**如何解读复现程度。**公开内容包括主干权重、独立决策头、序列化器、训练数据和两阶段脚本；作者当前训练指南演示**从完整的已发布OpenJev检查点继续微调**。如果研究问题是从原始Qwen独立重建首次训练，需要另行记录起始权重、决策头初始化和采样设置。作者在JevBench Public v1.3.0的231题上报告，OpenJev-4B准确率88.31%、Brier值0.1764，同次比较的TypeSafe Jev 1.13.0为86.15%、0.1816。题数、公开题型对数据设计的启发及Brier口径均由模型卡说明。这组数字只支持该套公开题上的比较。[发布文件](https://huggingface.co/shenjunhao/OpenJev-4B/tree/c02e46226549a64cc814716ad3b8e658ed977330)｜[训练起点](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/TRAINING.md#load-the-starting-model)｜[评测表和脚注](https://huggingface.co/shenjunhao/OpenJev-4B#3-evaluation-results)

## 2　vLLM-Jev：候选怎样进入推理引擎

![vLLM-Jev工作图及RadixFlow与原生调度器的关系](figures/vllm-engine.svg)

**图3｜据作者工程源码重绘。**图中只展开ZefanCai/Open-Jev-2B的候选打分路径。vLLM-Jev也为指针头、特定标记位置读出以及部分图像决策模型提供不同适配器。[候选与多题调度](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/vllm_jev/endpoint.py)｜[各读出类](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/vllm_jev/model.py)

同一张工单若提供四个部门，ZefanCai适配器会为每个部门构造一条输入。端点并发提交四条评分任务，vLLM在显存和词元预算内装配批次。模型在预填充阶段读取每条输入末位置的标量分数，服务端收齐四个分数后按当前题的温度归一化，再把概率映射回四个部门。**一次业务决策可以形成四条引擎请求；一个GPU执行批次还可以装入其他业务决策的候选。**共享缓存的前提是模型支持、开头词元匹配、缓存命名空间可共享、所需状态仍驻留。支持跨请求复用的原生后端默认给每个请求新的命名空间；受信任的调用方可显式复用同一`cache_salt`。[端点与聚合](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/vllm_jev/endpoint.py)｜[共享条件](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/docs/guide.md#shared-prefixes-across-system-one-requests)

### RadixFlow怎样填上一个执行批次的空位

[查看原图｜RadixFlow论文图2，展示限时准入、原生状态检查、本轮依赖等待与执行完成后的释放](https://arxiv.org/html/2610.18143v1#S3.F2)

**图4｜RadixFlow论文图2，作者原图。**以生产分支P、依赖分支A和独立分支D为例：当前批次已经选中P，A依赖P处理完才齐全的状态。若扫描队列停在A，虽然后面有可执行的D，GPU这一轮也可能空着位置。RadixFlow暂缓已确认依赖本轮P的A，继续检查D；P完成后再判断A是否可用。前缀树定位相同词元只是第一步，原生分配器还要验证注意力缓存和递归状态齐全。新贡献发生在**准入和选择哪一行工作**。[论文图1与图2](https://arxiv.org/html/2610.18143v1#S3.F2)｜[工程实现边界](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/docs/radixflow.md)

工程版RadixFlow默认关闭，作者核验的是带原生前缀缓存、同步调度、流水线并行度为1的vLLM 0.29.0配置。混合架构能使用状态依赖暂缓；全注意力模型可使用准入规则。必须获取全部词元隐藏状态且禁用前缀缓存的适配器保留该限制。较早的在线检查点实验与RadixFlow另有独立的启动和兼容条件。[调度器配置与状态检查](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/docs/radixflow.md)

### 缓存命中率、词元粒度与加速的关系

| 观察量 | 可以从中判断什么 |
|---|---|
| 已复用词元占比 | 基于真实HTTP用量，作者脚本计算`Σ cached_tokens / Σ prompt_tokens`。例如四个候选行各长100词元，其中两行各命中80词元，复用词元占比为40%；“至少有一处命中的行占比”为50%。这两个数的分母不同；缓存块查询命中率还须另数块查询总次数。[计数脚本](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/scripts/radixflow_demo.py) |
| 实验中复用率相同，吞吐仍变化 | 在ZefanCai/Open-Jev-2B、四选一、A800、每个条件每轮32请求、三次独立开启服务的实验中，短输入、并发1时，两种调度都复用45.13%的词元，吞吐从7.53升至11.54个决策/秒（＋53.3%）。该格未记录本轮依赖绕过。长输入、并发8时，两者都复用84.31%，吞吐从8.39升至8.77，且记录到待决分支被绕过。长输入、并发1时吞吐反降6.3%。作者报告每个配对选择相同，但概率存在差异。[对照表、方差及机制记录](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/docs/radixflow-benchmarks.md) |
| 匹配单位、物理块与状态检查点 | 设连续匹配31词元，简化为从零开始对齐、仅完整块可用。每块16词元最多覆盖16，块长为1时理论上可覆盖31。混合模型还需要第31词元处对应的卷积／递归状态，并且缓存要驻留、读出所需位置要可取。vLLM混合缓存设计文档为解释算法明确假设块长为1；mode-io旧在线前缀实验给出的开关是`--prefix-match-unit 16`，另一份Kev-27B贡献者记录在`block_size=784`下观测到3,896个输入词元中复用3,136个。三处说明支持的结论各有适用对象。[vLLM混合缓存设计](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/)｜[在线检查点实验](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/docs/guide.md#online-prefix-cache-experimental)｜[Kev配置与测试范围](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/docs/kev-prefix-cache-validation.md) |

**社区确有更细粒度复用，但要追到实现。**Juan的作者将同一状态、多道题分别接入mini-SGLang和nano-vLLM。前者的基数树源码对`page_size == 1`提供逐词元键，其他页长会向下对齐；作者给出的nano-vLLM实验固定块长256，短状态可能完全命不中整块。另一种形式见Blocks.ai的开源决策服务：先验证固定前缀的每个词元是否与本次完整输入开头相同，命中后只算变化的尾部，再把临时缓存裁回先前的前缀长度。上述材料分别说明了可配置的匹配粒度和实际部署中的固定前缀复用；TypeSafe线上服务的物理块长以及OpenJev-4B配置为逐词元持久缓存，均缺乏这几份材料的支持。[Juan作者实验](https://gozhiyuan.github.io/large-language-model/llm-inference/2026/09/23/jev-decision-models.html)｜[mini-SGLang的基数树实现](https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/kvcache/radix_cache.py)｜[Blocks.ai作者拆解](https://blocks.ai/blog/jev-open-model-doom#prefix-caching)

### SOLO-Jev把“理想可复用”和“真实复用”放进同一次实验

当大量已就绪的表格行都要接受同一项判断时，SOLO调整字段顺序，把共享值集中到开头，并将具有共同前缀的行相邻提交。受理规则相同、客户编号各异时，先写规则再写客户编号，可以让多个请求的开头一致。服务返回后，SOLO按原行位置收回答案。**模型看到的字段次序也会变化**，因此该优化同时需要测延迟和预测质量。[规划算法与执行过程](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/docs/architecture.md)

作者在AutoTrust JEV-9B的ContractNLI实验中，从64份合同得到1,088个决策，以17个已就绪的64条批次运行。下表的前3行均以SOLO布局送入的全部提示词元为分母，仅分子不同。最后一行回答另一个问题，即物理块粒度下的机会有多少兑现了。[实验协议](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/docs/profiling.md)｜[完整结果](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/validation/profiling/contract-nli-full-coverage-summary.json)

| 统计量 | 分子或计算方式 | 作者值 |
|---|---|---:|
| 理想逐词元匹配上限 | 前面出现过完全相同前缀的词元数 | 85.19% |
| 当前块边界下的理论上限 | 将每次匹配前缀向下取整到528词元块后求和 | 73.89% |
| 实际缓存词元占比 | vLLM报告的实际已缓存输入词元数 | 72.48% |
| 当前块上限兑现率 | 72.48%÷73.89% | 98.1% |

逐词元匹配与完整块匹配上限相差11.30个百分点，块上限与实测相差1.41个百分点。**85.19%是从相同输入序列推导的上限，不能当作`block_size=1`的GPU跑分。**该实验原始布局耗时293.64秒，SOLO为115.73秒，准确率由66.18%变为73.90%；两种布局逐题一致率为74.72%。这表明“保留字段内容”仍可能改变模型判断。[作者全覆盖实验与配对结果](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/docs/profiling.md#full-coverage-quality-pass)

[查看原图｜SOLO作者原图，展示ContractNLI布局对准确率、用时及三级缓存统计的影响](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/assets/profiling/contract-nli-full-coverage.svg)

**图5｜SOLO作者原图。**另一个专门测vLLM-Jev适配器的实验使用RTX 4090、ZefanCai/Open-Jev-2B、并发4和`--prefix-match-unit 16`。64行合成数据上，启用缓存时，字段重排使实测缓存输入占比由45.78%升至91.59%，用时由5.448秒降至3.254秒；关闭缓存读取后分别为9.618秒和9.374秒。这里的模型、配置和任务与图5的528词元块实验不同。[图5原图](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/assets/profiling/contract-nli-full-coverage.svg)｜[vLLM-Jev对照结果](https://github.com/0814wdwd/solo_jev/blob/c5bed0511f3c90a83774f1a01e37da6b0b60fa22/docs/vllm-jev.md#live-rtx-4090-validation)

### 能否直接用vLLM-Jev跑OpenJev-4B

**截至2026年12月10日，未找到mode-io已适配`shenjunhao/OpenJev-4B`的记录。**支持表中的`ZefanCai/Open-Jev-2B/9B`与`IamBusy/OpenJev-0.6B`是其他项目。ZefanCai适配器从每个候选的末位置直接读标量，OpenJev-4B还需要问题末向量、各候选末向量以及一次跨候选的集合自注意力。仅修改模型名或重用前者的标量读出，会改变模型的决策函数。公开可用的4B执行入口是作者自己的`DecisionEngine`。[vLLM-Jev支持表](https://github.com/mode-io/vllm-jev#supported-models)｜[ZefanCai模型注册](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/vllm_jev/public_models.py)｜[OpenJev-4B自己的运行方式](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/docs/INFERENCE.md)

**适合研究的对照。**如果选OpenJev-4B为主干，最直接的实验是在同一批请求、同一套权重下，先以`expanded`建立基线，再与作者的`shared_prefix`逐题比较。自变量可取共享状态长度、每请求题数和每题候选数，记录真实执行词元、总耗时、峰值显存、概率最大偏差和选择翻转数。若进一步移植到vLLM，需要为一整道题收齐全部候选端点，在分支合并后执行原集合头；还要检验命中前缀时能否取得问题末向量。这样才能区分重复计算被省去、调度吞吐提高以及读出方式被改变三种情况。以上是由公开架构推导出的实验设计。[OpenJev参考路径](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/decision/model.py)｜[共享前缀推理](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/prefix.py)｜[vLLM端点读出](https://github.com/mode-io/vllm-jev/blob/dfc2eb0d00e043025eeb6e414ee09146a0fbc602/vllm_jev/model.py)
