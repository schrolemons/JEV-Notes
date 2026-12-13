# Jev生态综述

**研究问题是：一个程序怎样把判断交给已有Jev，以及一个模型怎样对这项判断产生可信的概率。**前者的基本单位是一条可执行的工作流，后者的基本单位是一次候选打分。把两者放在同一个例子里就容易看清：工单系统决定何时询问、哪些部门此时可选、是否要人工复核；决策器负责根据工单和问题给这些部门打分。第三类资料——评测与问题设计——贯穿这两章，集中列在附录。

核对日期为**2026年12月10日**。选样从Jev AI Dev站点地图的六个中文入口出发，共发现264个不同站外网址。首页四项精选、星数榜靠前项目、TypeSafe公开的训练与推理说明，以及有源码或原始观测支持的不同技术路线都纳入对照。案例热度只影响选样，正文结论依据作者数据或实现。[入口统计与选样依据](00-入口与选样.md)

## 第一章　基于已有Jev的工作流接入与个性化应用

| 子类 | 谁决定问什么，结果如何进入代码 | 代表项目与原始说明 |
|---|---| --- |
| 分流与层级路由 | 事先定义队列、技能清单或分类树；模型可一次选择，或由程序逐层收缩候选，再分派任务。 | [jev-router](https://github.com/gargpratyush/jev-router) · [TypeSafe分层分类](https://docs.typesafe.ai/cookbooks/hierarchical_classification) |
| 检索筛选与重排 | 检索器先给候选，Jev评估相关性；程序负责保留、排序，以及应用用户自己的偏好权重。 | [Jev Search](https://github.com/superagents-lab/jev-search) · [Exa Decisions](https://exa.ai/blog/exa-decisions) |
| 动态动作闭环 | 环境每步生成合法动作，Jev选动作或目标；执行器改变状态，下一轮重新观察。 | [Jev Ultrafast](https://github.com/browser-use/jev-ultrafast) · [HEIST//ONE](https://github.com/AbdelStark/heist-one) |
| 检查、回退与升级 | 在生成或执行前后插入独立判断；代码按概率、证据和权限决定放行、重试或交人工。 | [jev-guard](https://github.com/leepokai/jev-guard) · [TypeSafe提取与核验](https://docs.typesafe.ai/cookbooks/sde_cascade) |
| 逐步构建结构化对象 | 先确定对象，再按对象生成字段问题；程序组合字段、验证约束，必要时追问。 | [Jev Creature Forge](https://github.com/Amine-LG/jev-creature-forge) · [TypeSafe购物车](https://docs.typesafe.ai/cookbooks/cart_from_primitives) |
| 持续感知与个性化 | 用户配置判定标准；新消息、设备状态或实时语音触发同类判断，程序更新持久状态或界面。 | [HA-Jev](https://github.com/AboveColin/HA-Jev) · [实时提纲跟踪](https://docs.typesafe.ai/cookbooks/intelliprompter) |
| 上下文与记忆筛选 | 用模型判断哪些记录值得保留、回忆或缩减，由程序决定下一次请求实际能看到什么。 | [Fast Jev Compaction](https://github.com/tamaratran/fast-jev-compaction) · [TypeSafe记忆系统](https://docs.typesafe.ai/cookbooks/basic_memory) |
| 从错误样本发现新问题 | 候选问题可以由另一个模型提出；Jev为有标签样本作答，下游模型利用这些答案做预测，再从错误中选下一轮要问的问题。 | [TypeSafe自动发现问题与特征](https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery) |

判断两个应用是否属于同一种工作流，可看**问题由谁提出、候选在哪里形成、哪一步必须等前一步结束、最终谁执行**。同是“智能体”标签，选一次路由与反复操作环境是两种设计；同是“个性化”，改问题、改候选、改程序阈值也发生在不同环节。每类的已实现项目、原始链接、证据和标签映射见[应用工作流详读](01-工作流接入与个性化应用.md)。

## 第二章　Jev及同类决策模型的架构探索、实现与优化

| 子类 | 代表实现 | 最值得比较的机制 |
|---|---|---|
| 官方模型与黑盒架构探索 | TypeSafe Jev、Archer Hume的独立实验 | 官方披露RLCD、并行采样、单次输入公共状态；黑盒实验提出内部结构假设，各自的证据不同。 |
| 限定候选词元的读出与校准 | Bespoke Nimble、AnyJev、LoopAI的27B OpenJev | 都可由语言模型末位置取得候选分数，但训练过的候选读出、免训练的位置去偏和多模态微调属于不同技术。 |
| 指针、候选表示与决策头 | Jeeves、Verdict、OpenJev-4B | Jeeves可用指针头直接选择或先推理；Verdict 2.0从候选标记位置打分；OpenJev-4B先分别编码候选，再让候选间交换信息。 |
| 多模态定位与候选核验 | Jev 1.14的Box、LoopAI OpenJev、MiniCPM-OCR-Jev | 从图像定位区域、在屏幕候选中选择目标、核对候选OCR是否正确，要求不同的输出头和评测目标。 |
| 推理服务、调度与缓存 | vLLM-Jev、RadixFlow、SOLO、Flide | 同一请求内共享状态、不同请求命中已有缓存、改变队列次序以填满GPU批次，可以分别省计算或提高吞吐，测量口径不同。 |

**如果要选择一个能沿着源码追到权重的架构方向，优先看OpenJev-4B。**同一条工单的每个候选先经共享的Qwen3.5文本主干编码，随后同题所有候选向量进入集合交互层。交换完整候选的顺序可以检验输出是否随候选一起交换；改变候选内容则允许模型重新衡量其余候选。这个区别把“选项换序应当稳定”与“选项之间应当能够比较”同时落到了可验证的结构上。[作者源码](https://github.com/ejhshen/OpenJev) · [权重和训练说明](https://huggingface.co/shenjunhao/OpenJev-4B)

- [TypeSafe官方架构、六种工作流模式与多模态模型](技术专题-TypeSafe与多模态.md)
- [四种社区模型的决策读出、训练与工作图](02-四种社区决策模型.md)
- [OpenJev-4B的推理与训练，以及vLLM-Jev的调度和缓存](03-OpenJev-4B与vLLM-Jev.md)
- [Laya、Kev与Flide的技术对照](技术专题-其他代表实现.md)
- [本地复现记录与运行方法](../docs/实跑-OpenJev-4B/README.md)

**本机验证。**对一笔同金额、同订单号的重复扣费，OpenJev-4B在一个请求里回答了三道题。它把工单分给“重复付款”的概率为0.999845，判断客户认识商户的概率为0.967164，对重复扣费证据强度给出1.603117分（满分2分）。生成的答案词元数为0。RTX 4060 Laptop采用未量化BF16骨干、FP32决策头，8层常驻显卡，其余按需调入，并使用PyTorch计算核。此样例验证了三种输出从真实权重到程序的路径；基准准确率、校准和服务器性能仍应按各自实验报告。[完整输入、输出与计时](../docs/实跑-OpenJev-4B/output.json)

在同一个模型实例上保持题目不变，切换两种执行路径，首选团队相同。共享前缀把实际处理的含补齐词元数从545降至253，但本机原候选顺序下的单次耗时从27.18秒升至69.62秒。把团队选项倒序再按名字对齐，展开路径的最大概率差小于十亿分之一，共享路径为0。这一对照说明两件事可以同时成立：候选换序相当稳定，而减少重复输入的收益仍要受硬件、内存放置和执行路径制约。[四次前向的输入、概率和计时](../docs/实跑-OpenJev-4B/comparison.json)

另外使用作者指定的fla-core 0.5.2计算核运行同一请求，仍选择“重复付款”（概率0.999843），Noul为0.967736，Score为1.607406。两种计算核的首选一致，浮点结果略有差别；首次内核编译的耗时单独保留在记录中。[FLA实跑记录](../docs/实跑-OpenJev-4B/output-fla.json)

## 附录　相关评测工具与方法

如果要优化应用，先固定真实工单，比较改问法、调阈值和拆问题后哪些行动改变了。如果要优化模型或服务，保持输入、权重和输出定义一致，再比较决策质量、换序稳定性、缓存命中、端到端延迟和吞吐。两套同名JevBench分别测量有真值时的能力与成本、以及改变问题后的概率一致性。[评测项目与三种原语的提问方法](附录-评测工具与提问方法.md) · [全部入口外链](../docs/附表-入口外链.csv) · [场景标签与项目链接](../docs/附表-标签与项目入口.csv)
