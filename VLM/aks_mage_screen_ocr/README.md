# 固定视觉和字幕后的画面文字证据

评测现有 VideoMME 子集全部 39 道 OCR 题（35 个视频），基线采用固定 K=20 的融合视觉和原 Codec 时间邻句，答对 30 题。题型仅用于界定实验样本。固定基线原有答案与提示摘要；检索仅使用题干。每个替换帧回原视频解码，使用 PaddleOCR PP-OCRv4 的中英文检测识别 ONNX 模型（RapidOCR 1.4.4 CPU 推理），无旋转分类。只读已选的替换帧；未命中关键时刻时，本版本不会主动扫描全片。

按文字框的行列关系组成局部文字组，避免表头、队名、计量单位与数值任意拼接。过滤低置信度识别，按题干词重合、数值问题匹配、识别置信度排序；去掉重复文字组，保留时间顺序和时间戳，限新增识别文本 256 token（提示标题另计）。不会删减原有字幕。无合格文字时复用完全相同的基线答案。

使用 VLMEvalKit/vlmeval_env，bash run.sh --cpu 准备，bash run.sh 续跑准备并运行问答。CPU 独立依赖位于 runtime/；模型已随 rapidocr_onnxruntime 的 wheel 提供。wheels.sha256 固定 CPU 依赖发行包；离线重建时校验这些 wheel，再用 pip install --no-deps --target runtime 安装。仓外 PaddleOCR 源码只用作参考。

results/active 指向当前协议；签名目录内的 checkpoint.sqlite 按题提交输入和预测，input_summary.json 为输入覆盖，predictions.json、summary.json 分别保存配对答案和改对／改错误差。跨题共享的 frames-*.sqlite 保存每帧原文、框和分数。无需存储截图、模型副本或视频副本。确认进展时可从源视频对应帧号重现。验证结果只能用于该 OCR 子集，不能外推为全量 714 题收益。

完整实验说明与验证结果见 [OCR 证据块归档](grounded_blocks/OCR_ARCHIVE.md)。
