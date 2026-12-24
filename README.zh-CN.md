# ByteIntent ｜ 一个拼写错误会让模型改判吗？

[下载离线演示](https://github.com/xiyv-ai/byteintent/releases/download/v0.1.0/byteintent.html) · [实验记录](EXPERIMENTS.md) · [英文首页](README.md)

用浏览器打开下载的 HTML，点击 **Add a typo**。把 “I lost my card” 中的 “lost” 改成 “lsot” 后，基线模型把挂失请求判成了卡片故障。增强模型仍把挂失排在第一位，但分数只有 20.7%。再试试 **Stolen card**，两个模型都会出错。演示使用种子 7，页面在本地推理。

![离线演示](reports/demo.png)

## 结果怎么读

在 BANKING77 的 77 个类别上，比较 5 种文本表示与 3 种分类器。去除训练侧 6 条与测试集重合的文本后，保留 9,997 条训练样本和 3,080 条测试样本。下面是 3 个随机种子下的平均准确率。

| 输入 | BPE + 两层网络 | 加入换位增强 | 变化（百分点） |
|---|---:|---:|---:|
| 原始文本 | 90.81% | 90.13% | −0.68 |
| 相邻字母换位 | 81.46% | 86.87% | +5.41 |
| 删除一个字母 | 83.52% | 87.29% | +3.78 |
| 重复一个字母 | 84.60% | 87.51% | +2.91 |

![固定训练步数下的增强效果和配对置信区间](reports/effects.png)

控制初始化、样本顺序和更新次数后，每次训练以 50% 概率用换位文本替换原样本。换位测试提高 5.41 个百分点，按测试样本做 2,000 次配对 Bootstrap 得到的 95% 区间为 +4.54 至 +6.37 个百分点。删字和重复字母只用于评估。以上均为合成扰动，真实用户输入的表现还需要单独验证。

**对照结果值得保留。** 字符三元组加两层网络在换位测试中达到 87.01%，略高于增强版 BPE 的 86.87%。只看原始文本，会漏掉这一点。[查看逐次运行结果](reports/runs.csv)和[各类别的错误变化](reports/intents.csv)。

## 不训练也能核对数字

从 [Release](https://github.com/xiyv-ai/byteintent/releases/tag/v0.1.0) 下载 `predictions.npz`、`augmented_predictions.npz` 和 `transfer_correct.npz`，放到仓库的 `artifacts/` 目录。运行 `python -m byteintent.audit`，即可从逐条预测和正误记录重新计算准确率、配对区间及错误转移总数，并与已提交的 CSV 核对。

## 实现与复现

- 将 CS231n 中练习的向量化 kNN、Softmax 和两层 ReLU 网络迁移到意图分类，使用 NumPy 手写反向传播，通过有限差分检查梯度。
- 从 CS336 的字节对编码训练练习出发，补齐编解码、词表存取与增量计数。训练只更新包含目标字节对的分词片段，用全量扫描实现交叉验证。
- 整合、扩展实验、测试、演示和文档使用了 AI 辅助。仓库不包含课程原始作业模板或上游大模型训练成果。

在 Python 3.11 及以上环境中进入仓库目录执行：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m byteintent all
python -m byteintent predict "I lsot my card" --model artifacts/augmented.npz
python -m byteintent.demo
```

首次运行下载并校验 [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77)（CC BY 4.0）。训练完成后，模型和离线页面保存在 `artifacts/`，图表与 CSV 保存在 `reports/`。要跳过训练，可从 [Release](https://github.com/xiyv-ai/byteintent/releases/tag/v0.1.0) 下载模型或离线页面。
