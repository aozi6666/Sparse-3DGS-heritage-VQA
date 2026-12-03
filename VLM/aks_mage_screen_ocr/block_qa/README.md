# 通用画面文字配对实验

本实验沿用本地 VideoMME 的全部 39 道 OCR Problems。固定 K=20 融合画布和原 Codec 时间邻句字幕，只改变追加的画面文字。对照来自已完成的同题推理，无 OCR 为 30/39，旧 OCR 为 29/39。

prepare.py 复用全帧 PP-OCR 结果和 cpu_block_audit 的二倍局部重读缓存。它按题干与空间邻近关系组织文字块，降低跨多帧重复出现的多词文字的优先级，过滤相同文本序列及同帧近似重复块。每帧最多两块，每题限 256 个额外 token，含时间戳。筛选只读取题干。本批题中的案例参与过错误分析，因此这里报告的是开发集上的配对结果。

在 vlmeval_env 下运行 bash run.sh --check 可用 CPU 检查全部视觉和文本输入。bash run.sh 执行问答，中断后用同一命令续跑。结果保存到 results 下按输入、程序和冻结对照生成的签名目录。checkpoint.sqlite 逐题提交，predictions.json 保留逐题输出，summary.json 分别汇报相对无 OCR、旧 OCR 的改对和改错。视觉张量在内存中生成，视频、模型、OCR 图像均不复制。
