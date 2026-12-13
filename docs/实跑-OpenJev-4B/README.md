# OpenJev-4B本机推理与复跑

已在Windows 11上的RTX 4060 Laptop GPU实跑发布权重。输入是一笔熟悉商户的一次购买，在同一订单号和金额下出现两条已入账记录。一个请求同时提出选项、是非和有序评分三道题。[请求原文](decision.json)、[模型完整返回、版本和文件校验记录](output.json)

使用发布配置指定的**fla-core 0.5.2**运行expanded路径，三项输出分别为重复付款**0.999843**、认识商户**0.967736**、证据强度**1.607406/2**。首次同步前向约56.77秒，包含首次编译Triton内核以及小显存设备上的权重调入。下表及随后四组对照采用Transformers的PyTorch备用计算核，可对照观察两种Delta规则实现的数值差异。[发布配置计算核的实跑记录](output-fla.json)、[作者对计算核的选择](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/models/qwen35/kernels.py)

| 问题 | 实际返回 | 含义 |
|---|---|---|
| 工单应分给哪个团队？ | 重复付款0.999845，未识别付款0.000088，实体卡配送0.000067 | 三个候选组成一个归一化分布。模型返回的confidence另为0.998521。 |
| 顾客是否认识商户？ | Noul为0.967164 | 模型给“是”的概率。 |
| 有多强的证据支持重复扣费？ | Score为1.603117，量表0至2 | 三个等级的概率依次为0.035051、0.326781、0.638168。把等级按概率加权，得到连续分数。 |

这次请求的expanded路径处理了545个含批次补齐的词元。按协议去掉候选分支中重复的状态和问题后是233个逻辑输入词元；直接把各分支长度相加是525。模型没有生成答案词元。同步测得一次三题推理用时22.94秒，模型加载用时3.43秒，PyTorch统计的GPU峰值分配为2963.4MiB。三项来自同一次运行，显存计数仅覆盖当前进程的PyTorch张量分配。[实跑记录](output.json)

## 候选换序与共享前缀的对照

在同一份已加载的权重上，依次运行两种推理路径，每种各跑一次原顺序、一次倒序。只倒转route题的三个候选，候选名、解释、工单和其他两题均保持相同。下表来自这次四次前向的连续记录。[对照请求、逐题返回和差值](comparison.json)

| 执行路径与候选顺序 | 含补齐实际词元 | 重复付款概率 | 认识商户概率 | 证据评分（0至2） | 三题耗时 |
|---|---:|---:|---:|---:|---:|
| expanded，原顺序 | 545 | 0.999845 | 0.967164 | 1.603117 | 27.18秒 |
| expanded，倒序 | 545 | 0.999845 | 0.967164 | 1.603117 | 27.37秒 |
| shared_prefix，原顺序 | 253 | 0.999838 | 0.967834 | 1.604835 | 69.62秒 |
| shared_prefix，倒序 | 253 | 0.999838 | 0.967834 | 1.604835 | 66.55秒 |

按候选名重新对齐后，倒序在expanded路径造成的最大候选概率差为8.73×10⁻¹¹，在shared_prefix路径为0。同一原顺序切换执行路径后，三个评分等级中最大的概率差为0.002685，两条路径的首选团队一致。共享前缀将含补齐的实际词元数降低53.6%，本机计时反而更长。这里权重需要按需调入，且每种顺序仅一次记录，无法据此确定造成耗时差的单一原因，也不能外推其他问题的排列稳定性。[路径实现](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/prefix.py)

## 固定版本与计算路径

| 项 | 本次设置 |
|---|---|
| 代码 | ejhshen/OpenJev，提交`0a651ed670ce38ff9908285b4396d3b8d5eabe29` |
| 权重 | shenjunhao/OpenJev-4B，版本`c02e46226549a64cc814716ad3b8e658ed977330` |
| 软件 | Python 3.12.10、PyTorch 2.10.0+cu130、Transformers 5.12.1、Accelerate 1.16.0 |
| 精度 | 骨干为BF16、决策头为FP32，直接加载发布的三个分片和独立决策头 |
| 本机放置 | 32层中前8层常驻显卡，词嵌入和其余层按需从磁盘上的safetensors经主机内存调入GPU。分支微批大小为3。 |
| 计算核 | 此记录采用Transformers的PyTorch门控Delta规则算子，注意力实现为SDPA。发布配置指定fla-core 0.5.2。 |
| 温度 | 权重自带的calibration.json为`temperature=1.0, fitted=false`。 |

脚本核对源码Python文件集合和发布清单的散列值，再调用作者的DecisionEngine。为适应小显存，脚本改写了本次进程中骨干的加载放置方式，并在选择torch模式时显式启用原生算子。问题序列化、候选编码、候选间交互、决策头、温度和结果格式均沿作者代码执行。卸载、不同计算核、短样本和设备条件都会影响延迟；这里的计时用于复核这台机器完成了什么。[运行脚本](run_openjev.py)、[作者推理引擎](https://github.com/ejhshen/OpenJev/blob/0a651ed670ce38ff9908285b4396d3b8d5eabe29/src/openjev/runtime/engine.py)、[发布权重](https://huggingface.co/shenjunhao/OpenJev-4B/tree/c02e46226549a64cc814716ad3b8e658ed977330)

## 在具备BF16的NVIDIA显卡上复跑

以下命令使用PowerShell、Git、uv和与CUDA 13.0兼容的显卡驱动。从本目录运行。此机已有固定源码、权重和隔离环境，直接运行第二段即可。新机器执行第一段准备资源，首次需下载约8.45GB模型权重。

```powershell
$cacheRoot = Join-Path $env:LOCALAPPDATA 'JevResearch'
$sourceDir = Join-Path $cacheRoot 'OpenJev-source-0a651ed'
$weightDir = Join-Path $cacheRoot 'OpenJev-4B-c02e462'
$venvDir = Join-Path $cacheRoot 'openjev-env'
$pythonExe = Join-Path $venvDir 'Scripts/python.exe'
New-Item -ItemType Directory -Force $cacheRoot | Out-Null
git clone https://github.com/ejhshen/OpenJev $sourceDir
git -C $sourceDir checkout 0a651ed670ce38ff9908285b4396d3b8d5eabe29
uv venv --python 3.12 $venvDir
uv pip install --python $pythonExe --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0
uv pip install --python $pythonExe --index-url https://pypi.org/simple transformers==5.12.1 accelerate==1.16.0 safetensors==0.8.0
& (Join-Path $venvDir 'Scripts/hf.exe') download shenjunhao/OpenJev-4B --revision c02e46226549a64cc814716ad3b8e658ed977330 --local-dir $weightDir
```

```powershell
$cacheRoot = Join-Path $env:LOCALAPPDATA 'JevResearch'
$pythonExe = Join-Path $cacheRoot 'openjev-env/Scripts/python.exe'
$sourceDir = Join-Path $cacheRoot 'OpenJev-source-0a651ed'
$weightDir = Join-Path $cacheRoot 'OpenJev-4B-c02e462'
& $pythonExe ./run_openjev.py --source $sourceDir --artifact $weightDir --verify-hashes --output ./new-output.json --comparison ./new-comparison.json
```

运行程序只读本地模型。使用`--input`可换成同样格式的请求。加入`--comparison`时，输入须含名为route的Choice题，程序在同一模型实例上分别运行原候选与倒序候选，并按候选名对齐两份分布；同时比较expanded和shared_prefix。单次运行则可用`--execution`任选一条路径。显存紧张时可减小`--gpu-layers`和`--microbatch`，更多层将按需从磁盘读入。

### 复跑发布配置的FLA计算核

在前述环境上，安装仅供本次调用使用的Windows扩展目录。这里让Triton找到随Windows wheel附带的CUDA工具和C编译器。作者代码校验fla-core版本并保留普通归一化；此配置中卷积由PyTorch执行，门控Delta规则由FLA计算。运行结束后，可关闭该PowerShell窗口恢复原环境。[Windows实跑记录](output-fla.json)

```powershell
$overlay = Join-Path $cacheRoot 'openjev-fla-overlay'
uv pip install --python $pythonExe --target $overlay --no-deps triton-windows==3.6.0.post26 fla-core==0.5.2 einops==0.8.2
$env:PYTHONPATH = $overlay
$env:CUDA_PATH = Join-Path $overlay 'triton/backends/nvidia'
$env:CC = Join-Path $overlay 'triton/runtime/tcc/tcc.exe'
& $pythonExe ./run_openjev.py --source $sourceDir --artifact $weightDir --kernels fla --output ./new-output-fla.json
```
