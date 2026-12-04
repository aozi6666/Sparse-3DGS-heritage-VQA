# 按键提示后回看：一次 CPU 核验

本目录仅用于 132-2 的可删试验，生产问答与评测入口不导入本目录。题目询问按 R 后发生什么。89 秒的 AKS 完整帧带有技能提示，随后一张 AKS 帧在 102 秒，保留 Codec patch 的下一来源时刻在 103 秒。

运行 review.py 顺序解码第 2670 至 2760 帧（30 fps，含两端），每 0.2 秒导出一张至 results/review.jpg。核验图见 review_89_92.jpg。角色移动、技能文字和特效可见，未观察到足以区分正确选项的目标被击飞过程。该时间锚点能够定位技能介绍，但从这三秒内无法确认施放或命中。本案例止于 CPU 核验，无定点补帧的准确率结论。

    source /root/autodl-tmp/VLMEvalKit/vlmeval_env/bin/activate
    cd /root/autodl-tmp/Sparse-3DGS-heritage-VQA/VLM/aks_mage_screen_ocr/anchor_revisit_pilot
    python review.py
