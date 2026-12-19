# PSML-Flow | 基于残差学习与专家选择的网络流频率估计

机器学习课程项目。参考 [Post-Sketch Machine Learning](https://github.com/aka334/PS-ML) 的分类与分组回归思路，在 Count-Min Sketch 上研究特征、回归目标、输出约束和专家选择。独立实现部分流程，使用本地 CAIDA、MAWI 数据。

- [基础版](baseline/) 包含 CM、直接回归、加权回归、阈值分组和随机森林分组。Oracle 使用真实分组，仅用于诊断。
- [优化版](optimized/) 保留基础对照，增加概率融合、自适应阈值和输出约束。后续四个脚本依次研究特征、残差监督、异构专家和随机种子稳定性。
- [实验摘录](evidence/) 保存四次实验归档中的汇总 CSV。文件仅改名，未重新计算。无原始流量、训练模型或本机日志。

## 环境与快速验证

原实验使用 Windows、Python 3.13.16 和 CPU。在仓库根目录打开 CMD，依次执行以下命令。合成示例只检查流程。

```bat
py -3.13 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r optimized\requirements.txt
cd baseline
python -m unittest -v
python run.py --demo --out results\demo
cd ..\optimized
python -m unittest -v
python run.py --demo --out results\demo
```

## 真实数据复跑

继续在 optimized 目录执行。需自行准备有使用权的 caida_ip.dat 和 mawi_ip.dat，放在用户桌面。每条记录为有序源、目的地址对，各 4 字节，无文件头。按原顺序切窗，每窗 100 万条。完整留出评估需 CAIDA 前 2500 万条、MAWI 前 3000 万条。使用全新目录，保留各阶段生成的模型，仅加载自己训练的模型。

```bat
python run.py --data "%USERPROFILE%\Desktop\caida_ip.dat" --tau 100 --out results\optimized-caida-128
python run.py --data "%USERPROFILE%\Desktop\mawi_ip.dat" --tau 100 --out results\optimized-mawi-128
python feature_study.py
python validate_targets.py
dir /b /ad results\target-study-*
```

使用默认 128 KiB、种子 42、60 轮上限和 100 棵树。若单独运行基础版，在 baseline 下执行相同两条 run.py 数据命令，输出目录前缀改为 baseline。窗口 0–5 训练，6–7 验证，8–9 探索，后续窗口留出评估。

把下方 TARGET_DIR 替换为上一步本次成功生成的 target-study- 开头的文件夹名。再将 EXPERT_DIR 替换为本次生成的 expert-final- 开头的文件夹名。两者均不带 results 路径和 .zip 后缀。整理版将原实验固定的时间戳改为显式参数。

```bat
python expert_holdout.py --study TARGET_DIR
dir /b /ad results\expert-final-*
python seed_stability.py --reference EXPERT_DIR
```

## 结果复核

feature 文件记录特征消融与分类置信度，target 文件记录监督目标与边界约束，expert 文件记录种子 42 的留出结果。多种子实验复用 42 并补训 123 和 2026。

在 [seed_selection.csv](evidence/seed_selection.csv) 按 dataset、seed 和 model 筛选。adaptive_AAE 与 adaptive_MacroAAE 分别按验证集整体平均绝对误差、大小流等权平均绝对误差选择配置。low、high 和 gamma 分别表示小流专家、大流专家和融合阈值。留出集指标见 [seed_per_seed.csv](evidence/seed_per_seed.csv)，跨种子统计见 [seed_summary.csv](evidence/seed_summary.csv)。
