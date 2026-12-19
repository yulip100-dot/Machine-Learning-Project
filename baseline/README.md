# PS-ML 流大小估计课程项目

核心部分复现。参考 Karki 等，Post-Sketch Machine Learning for Accurate Flow-Size Estimation Across Sketch Structures，IEEE Transactions on Networking 34 (2026)，尤其式（5）至（12）。[作者仓库](https://github.com/aka334/PS-ML/tree/b46a6359d65f0ece2fb30aa7f039c3d267fa6d6e) 的 cms.py、classifier.py、regressorColdItems.py、regressorHotItems.py 和 testmodel.py 为流程依据。本项目独立实现，未打包作者源码或数据。

运行步骤见[项目说明](../README.md)。

## 实现与差异

- 每行 32 位无符号计数器，4 行，--kib 128 仅指 CM 容量。向量化混合哈希替代作者的 mmh3。按不同流批量累加频数与逐包 CM 计数等价，不能用于测逐包吞吐量。
- 特征为四行计数、相对偏差的均值/方差/中位数及最小计数。按论文使用训练集 MinMax 归一化。作者公开脚本另用原始计数统计量、StandardScaler 和随机划分，输入原为制表符分隔文本。
- --tau 0 默认按训练流频数第 99 百分位向上取样本值，至少 2。--tau 10000 可用论文固定阈值。按论文 y>=tau 为大流，作者 classifier.py 将等于 10000 归小流。验证集有组为空时终止，不用测试集补齐样本。
- RF 100 棵，深度 20，min_samples_split=20，min_samples_leaf=6。CPU 使用 sklearn MLP 替代 Keras，64×64 ReLU，Adam 0.001，每组标签按训练均方根缩放、预测还原。按 sqrt(1+y) 传入样本权重，sklearn 按批权重和归一化，非逐行复刻 Keras。--epochs 60，验证损失早停耐心 10，--seed 42。未加入人工大流。两个专家按真实组训练，预测时以 RF 概率超过 0.5 选择大流专家。
- M0 原始 CM，M1 单 MLP，M2 加权单 MLP，M3 按 CM 阈值分组，M4 RF 硬分组。Oracle_only 用真实标签选组，仅诊断。回归输出未经裁剪，可能为负。M2 和 M3 参数量不同，不能单独证明分组贡献。
- windows.csv 窗口统计，config.json 参数，history.csv 验证损失，model.joblib 模型，classifier.csv 分组指标，metrics.csv 按流统计 AAE、ARE（比例）、RMSE。near 为真实频数在 [tau/2,2tau] 内的子集，空组不报告。重复实验请使用新 --out。--demo 使用合成 Zipf 及缩小的训练配置，只验证功能。禁止将其当作真实结果。
