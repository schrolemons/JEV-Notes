# 从TypeSafe的公开架构到多模态决策器

## 官方Jev能确定到哪一层

TypeSafe把模型训练成一个可以嵌入程序的判断函数。开发者传入公共状态和若干独立问题，为每道题规定允许的结果。服务读入状态，让多道题并行求值，返回各自的结果。TypeSafe在发布文中披露了专门构建的模型架构、并行采样器，以及面向校准决策的强化学习方法RLCD。RLCD要训练出有意义的概率：在许多有代表性的样本上，给出约0.8概率的事件应约有八成发生。TypeSafe没有在所查技术资料中给出可重建其骨干、选项交互层、奖励公式或训练数据的规格。[模型发布文](https://typesafe.ai/blog/introducing-system-one-models-and-jev) · [RLCD说明及作者原图](https://docs.typesafe.ai/introduction/machine-learning-primer) · [模型规格](https://docs.typesafe.ai/models)

[查看原图｜TypeSafe作者原图。预训练模型经过不同后训练分支，RLCD分支输出决策。](https://docs.typesafe.ai/introduction/machine-learning-primer)

图1沿用TypeSafe官方训练图。图中的分叉解释训练目标。图2根据官方文档补绘一次请求与程序行动之间的关系，读图时可从中间一行开始。[图1来源](https://docs.typesafe.ai/introduction/machine-learning-primer) · [图2依据](https://docs.typesafe.ai/concepts/system-one)

![TypeSafe公开的训练目标、请求路径和应用执行关系](figures/typesafe-function.svg)

以退款工单为例，宿主程序先取客户消息、交易记录和退款政策，让Jev分别判断“是否要求退款”和“证据是否支持重复扣款”。这两题可同时送入；程序读出概率后再核对订单、原付款状态和授权条件。若程序必须先选中一条交易，才知道要下载哪一份凭证，那么读取凭证和判断新证据属于下一阶段。**一次请求容纳多道题、一项申请触发多次请求、多个服务请求并发**，分别发生在不同层。[官方工作流示例](https://docs.typesafe.ai/concepts/system-one) · [并行问题实测](https://docs.typesafe.ai/cookbooks/parallel_questions)

### 两种常被混在一起的优化

**模型侧。**RLCD优化决策概率，专用并行采样器负责高效返回多个类型化输出。官方文档明确写出同一请求内状态读一次、每道题独立评估。作者没有据此承诺不同服务请求之间的缓存命中率，也未披露物理KV块大小。Archer Hume另用约一万次黑盒调用研究上下文长度、问题顺序和延迟，提出因果骨干、候选交互和可能的稀疏专家结构；作者把稀疏结构列作最不确定的部分。其交互工作图值得对照读，仍属于作者假说。对比公开的OpenJev-4B能说明一种实现可行，无法反推出TypeSafe使用相同模块。[TypeSafe模型规格](https://docs.typesafe.ai/models#context-length) · [黑盒文章及作者交互图1](https://archerhume.com/posts/jevs-architecture-unmasked)

**应用侧。**官方支持把私有资料放进状态，把规则和边界写进问题，再由代码调整组合权重。各账户共享同版本模型权重。即使训练了一个读取Jev概率的下游分类器，发生变化的也是下游程序；这对理解“个性化”的位置尤其重要。[模型定制说明](https://docs.typesafe.ai/models#customizing-jev) · [下游特征学习案例](https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery)

## 官方给开发者的六种组织模式

以下流程沿用TypeSafe官方模式，同一工单可组合使用多种。这里的“同时”专指独立问题在同一模型请求中求值；若第二阶段的输入要由第一阶段生成，就要在程序中建立前后依赖。[官方模式目录](https://docs.typesafe.ai/patterns)

| 模式 | 谁出题，谁决定下一步 | 对性能或可靠性的影响 |
|---|---|---|
| 预先并发提问 | 程序预先知道几个可能分支，把各分支的独立问题同一请求发给Jev，收到答案以后只取实际分支用到的结果。 | 省去网络往返和重复输入长状态。若分支要用到尚未产生的新状态，不能提前问。[Speculative fan-out](https://docs.typesafe.ai/patterns/fan-out) |
| 先用Noul筛选 | 程序先问是否满足进入下一阶段的条件，过门槛才安排昂贵分类、检索或人工操作。 | 节省被筛掉样本的后续工作；需用标注样本检查被错误挡掉的比例。[Noul筛选](https://docs.typesafe.ai/patterns/noul-screen) |
| Choice旁配Noul | 同一状态下并问“选哪个”和“是否有候选适用”，代码决定接受选择还是转交其他流程。 | 显式处理所有候选都不适合的情况，特别适合运行时拼装候选集。[Companion Noul](https://docs.typesafe.ai/patterns/companion-noul) |
| 按置信度分流 | 程序既读评分位置，也读评分分布是否集中。可以让低置信度工单先人工处理。 | 将“有多紧急”和“多确定这个紧急程度”分开。相邻等级跨越业务切点时，还应检查阈值两侧的概率质量。[按置信度分流](https://docs.typesafe.ai/patterns/confidence-routing) |
| 按行动概率分流 | 程序读取将要执行的选项的概率，为查看记录、发出退款等不同操作设不同门槛。 | 行动后果不同，容许误判的比例也不同。在自己的保留集上核对自动处理量与误处理率。[按概率分流](https://docs.typesafe.ai/patterns/probability-routing) |
| 多维评分后组合 | 先拆成可独立判断的维度，各问一题；不同量表先归一化，再由代码按业务权重合成。 | 用户调整偏好只需改代码中的权重，可以保留每一维判断供解释和复核。[组合评分](https://docs.typesafe.ai/patterns/composite-scoring) |

一个有边界的性能数字来自官方批处理实验。同一篇约5.4万字符的文档配13道独立问题；作者比较一次装下13题与顺序发送13次单题请求，报告前者耗时约为后者的1/11.8、费用约为1/12.2。该实验固定了文档、模型版本及请求组织方式。不能据此推导任意长度均有接近13倍的增益，也不能当作两个GPU引擎的吞吐对比。[实验代码、输入和逐次观测](https://docs.typesafe.ai/cookbooks/parallel_questions)

## 多模态实现究竟改了哪里

截至核对日，官方模型表列出Jev 1.13与1.14均可使用图像，1.14增加Box。图像与Box仍标为实验能力。Box给出相对图像宽高的矩形四边及置信度，普通程序把坐标转换为像素、裁切或覆画。两版默认每请求和每题上下文分别是64k和32k，另可开启长上下文；长度上限与对某一任务的可靠程度是两个指标。Jev AI Dev部分早期资料仍写只收文本，研究当前官方能力应以版本表为准。[版本与上下文](https://docs.typesafe.ai/models) · [发布说明](https://typesafe.ai/blog/jev-1-14) · [Box定义](https://docs.typesafe.ai/primitives/box)

![三种多模态决策组织方式](figures/visual-decisions.svg)

| 公开实现 | 一条信息实际怎样通过模型 | 研究时能借鉴什么 |
|---|---|---|
| **TypeSafe Jev 1.14发票复核** | 先有OCR提取值；给Jev看整页，寻找字段、评估提取值；利用Box裁出局部，再问字段是否匹配。程序合并整页和局部两次判断。作者示例里，某号码整页得0.88，局部仅0.18，正是局部核验触发了复核。 | 模型输出空间位置后，程序据此构造下一次模型请求。作者例子只有两张发票，0.25是这项演示的复核阈值。[官方工作图与代码](https://docs.typesafe.ai/cookbooks/ocr_confidence_bounding_boxes) |
| **LoopAI发布的openjev/openjev，27B** | 输入截图、DOM或文本和候选操作。辅助程序把候选映射为字母，模型在首输出位置对这些字母打分，辅助程序校准后恢复选项。每题至多52个候选可一次评分；更多时分组后再选。 | 属于“从词表读取候选”的路线，版本支持视觉与否还取决于部署格式。作者的GGUF文本版与可看截图的服务版应区分。这里的27B与shenjunhao/OpenJev-4B是两个独立发布。[模型卡与服务路径](https://huggingface.co/openjev/openjev) |
| **OpenBMB的MiniCPM-OCR-Jev，2B** | 保留Qwen3.5-2B的视觉编码器和语言骨干，替换语言模型输出头为二分类头。输入为同一区域的原图、OCR候选文本和候选渲染图，输出该候选正确性的分值。多个解析器提出多个候选时，逐个评分、选优或转人工。 | 专用模型改变了读出头，也改变了候选的单位。候选必须对应同一区域；所有解析器都错时，排序也造不出正确候选。结合AUROC看区分能力，再按自己的人工成本决定阈值。[作者模型卡、结构及实例如图](https://huggingface.co/openbmb/MiniCPM-OCR-Jev#architecture) |

这三条路线分别把模型放在**定位并复核、在合法动作里选择、判断某个候选是否正确**的位置。它们可以对相似的屏幕或文档工作，却需要不同训练信号、输出头和评测方法。尤其不要把带“Jev”字样的视觉模型当成TypeSafe官方模型的权重或架构披露。
