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


v2.0 无需额外训练的优化与消融


1. M5 使用 RF 的 predict_proba 大流概率 p 计算 (1-p)·小流预测 + p·大流预测。该概率是叶结点类别比例的树间平均，未做校准。
2. M6 仅在 max(p,1-p)<gamma 时融合，否则沿用 M4。M7 仅将 M4 输出裁剪到 [1,CM]，M8 则裁剪 M6。已出现的流满足 1≤真值≤CM，投影不会增大单样本绝对误差或平方误差。对未出现元素、抽样或有符号更新不适用。若没有越界预测则无收益。
3. 用验证集裁剪后的 AAE 选 gamma，同分时优先较少融合及较小阈值。0.5 表示退回硬分组。M6 与 M8 共用该阈值，M6 未单独调优。M7 与 M8 的差异用于检验融合在边界约束外是否仍有增益。测试结果可能变差，需如实报告。
4. validation_grid.csv 记录搜索过程，routing.csv 记录阈值、测试融合数和 M4 越界数。为在同一样本上比较所有方法，离线脚本预计算两个专家的预测，融合比例并非实测推理加速。训练和测试只需一次，运行 v2 会生成 v1 全部基线。
