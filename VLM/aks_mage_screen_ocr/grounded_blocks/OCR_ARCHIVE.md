# AKS＋Codec 视频问答中的 OCR 证据块

## 问题与目标

视频画面中的文字可以补充字幕遗漏的按键、读数和标题。整段追加 OCR 也会引入台标、广告或残缺的排名。目标是在固定视觉输入、原 Codec 时间邻句字幕和每题最多 256 个额外 OCR token 的条件下，减少错误干扰，同时保留能定位事件或支持答案的文字。

## 原理与改进

```mermaid
flowchart TD
    A[视频和题干] --> B[固定 K=20 的 AKS＋Codec 画布]
    B --> C[取得被替换画布的槽位与原帧]
    C --> D[读取原分辨率 PP-OCR 文字与坐标框]
    D --> E[按几何位置组行 保留标签与值]
    E --> F[依据题干筛块 跨时刻去重 按时间排序]
    F --> G{有可用证据块}
    G -->|有| H[追加时间 画布编号与文字 最多 256 token]
    G -->|无| I[沿用原输入]
    B --> J[融合画布与原 Codec 时间邻句字幕]
    J --> K[Mage-VL 问答]
    H --> K
    I --> K
```

首版使用题干、时刻、文字框和启发式规则。保留单字符按键，按行绑定节次与读数；计数时可将标题和相邻的集号成组去重；排名缺少明确的名次与对象绑定时允许弃用。提示给出时间和画布号，检查点另外保存原帧、槽位及像素坐标。证据块路线使用已有全帧检测框，旧整段 OCR 路线也使用过局部放大重读，比较反映两套完整策略的差异。

## 本地 VideoMME 回顾性结果

共 238 段视频、714 道题，各方案使用相同视觉画布与字幕。改对与改错均逐题相对无 OCR 计算。

| 追加文字策略 | 正确率 | 改对 | 改错 |
|---|---:|---:|---:|
| 无 OCR | 536/714（75.07%） | — | — |
| 整段 OCR | 539/714（75.49%） | 13 | 10 |
| 整题门控 | 540/714（75.63%） | 4 | 0 |
| **带时间和画布号的证据块** | **541/714（75.77%）** | **7** | **2** |

171 题使用了新提示，543 题复用完全相同的基线输入。该轮问答用时 7 分 46 秒，计时利用了已有检测和基线缓存。证据块恢复了整段 OCR 的全部 10 道改错题，保留了其 13 道收益题中的 4 道，另外答对 3 道前两组都错的题，并新增 2 道错误。相对整段 OCR 直接配对为改对 13、改错 11。

工程验收中，第三节 6.3 秒及七个片段标题两题答对；按 R 题准确定位到第 23 张画布仍答错；第一名国家题因排名行不完整而回退并答对。现有结果支持这批题上的干扰减少。视频参与过诊断，泛化需另用未见视频验证。

## 归档与复核

同目录的 `archive/` 保留原始汇总、协议、验收文本、压缩逐题预测、整题门控决策及证据块 SQLite 检查点。检查点含 inputs 和 qa 两表，可逐题回查完整证据块和生成记录。校验与复跑命令从 grounded_blocks 目录执行：

```bash
(cd archive && sha256sum -c SHA256SUMS)
source /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/activate
bash run.sh cpu
bash run.sh qa-retrospective
```

复跑依赖服务器现有视频、冻结的视觉与字幕缓存、OCR 框及模型。仅复核已发布结果时可以直接解压归档，无须 GPU。

## 参考论文

- M4‑ViteVQA 提供跨帧场景文字与视觉联合推理的任务依据。[Towards Video Text Visual Question Answering: Benchmark and Baseline，NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/e726197ffd401df4013cd9f81007b5cf-Abstract-Datasets_and_Benchmarks.html)
- MoReVQA 的事件解析、定位和推理分工启发了用文字定位画布、再交给 Mage-VL 判断的设计。[MoReVQA，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Min_MoReVQA_Exploring_Modular_Reasoning_Models_for_Video_Question_Answering_CVPR_2024_paper.pdf)
