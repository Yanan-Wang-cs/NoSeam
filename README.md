# NoSeam: Exposing a Detection Gap in Whole-Frame Person Editing

**English** | [中文](#中文说明)

[**Paper (arXiv)**](https://arxiv.org/abs/2612.22751) · [**Project page**](https://yanan-wang-cs.github.io/NoSeam/) · [**Dataset (HF)**](https://huggingface.co/datasets/yananwang-MBZUAI/NoSeam)

Face-forgery detectors are trained and tested on paste-back swaps: a face or head is generated locally and pasted back into
the real frame, which leaves a compositing seam. Recent video and image editors regenerate the whole frame instead, so there
is no seam. NoSeam applies both kinds of edits to the same real clips and reference identities, with the same encoding and
the same real controls, so the two pipelines can be compared directly. On head swaps, the four strongest of 29 detectors
catch 67% of paste-back fakes at 1% false-positive rate, but only 22% of whole-frame fakes.

This repository holds the project page (`docs/`) and the evaluation code (`eval/`). The data is on Hugging Face under a
gated, non-commercial research license. NoSeam is a test set and does not include a detector: you score the samples with
your own detector and `eval/evaluate.py` computes the metrics of the paper.

---

## Contents

0. [Repository layout](#0-repository-layout)
1. [Dataset](#1-dataset)
2. [Download](#2-download)
3. [Quick start](#3-quick-start)
4. [Evaluate a detector](#4-evaluate-a-detector)
5. [Notes](#5-notes)

---

## 0. Repository layout

```
eval/evaluate.py     AUC and recall at 1% FPR per cell and per group, with the negatives used in the paper (numpy only)
eval/quickstart.py   reads samples straight from the released tars and writes scores.csv; put your detector in score_image
docs/                project page (GitHub Pages)
```

## 1. Dataset

| Split | What it is | Real | Edited |
|---|---|---|---|
| **P2** main test set | real clips of new identities, each swapped to a different, unseen identity | 2,470 core + 7,581 extra real negatives | 8 paste-back, 10 whole-frame video (7 methods), 4 whole-frame image cells |
| **P1** aligned set | HeadSwapBench test clips; each editor restores the original person, so every fake is frame-aligned with its real clip | 689 clips, 102 identities | 8 paste-back, 7 whole-frame video, 4 whole-frame image cells; extra (not in group scores): full-step VACE-14B, 2 hard-paste seam controls, LivePortrait reenactment |
| **Training split** | the detector-training data of the paper: the same editors on HeadSwapBench training identities, disjoint from P1 and P2 | 2,500 train + 735 val clips, plus VAE round-trip reals | the 9 groups of the Full NoSeam recipe and the ablation groups |

- P1/P2 videos keep the original audio of their source clip (where the source has audio), so the fakes stay lip-synced with the real speech. Training clips are silent.
- Each editor is one uncompressed tar whose files are named by clip key, so real and fake samples pair by name.
- `metadata/{P1,P2,train}.csv` list every sample: method, category (paste-back / whole-frame video / whole-frame image / real), task, identity and source corpus.
- The dataset card describes the training recipe. The FF++ replay data used in training is third-party and not included.

## 2. Download

Request access on the [dataset page](https://huggingface.co/datasets/yananwang-MBZUAI/NoSeam), then:

```bash
pip install -U huggingface_hub
hf auth login                      # the account that was approved
hf download yananwang-MBZUAI/NoSeam --repo-type dataset --local-dir ./NoSeam          # everything (about 80 GB)

# only the main test set
hf download yananwang-MBZUAI/NoSeam --repo-type dataset --local-dir ./NoSeam --include "P2/*" --include "metadata/*"
```

Give each pattern its own `--include`; patterns listed after a single `--include` are not applied.

## 3. Quick start

The files need no preprocessing: every sample is a ready-to-use `.mp4` or `.png`. To try the data without the full download,
fetch the metadata and three cells (about 4 GB):

```bash
git clone https://github.com/Yanan-Wang-cs/NoSeam && cd NoSeam
hf download yananwang-MBZUAI/NoSeam --repo-type dataset --local-dir ./NoSeam \
    --include "metadata/*" --include "P2/videos/real_N0.tar" --include "P2/videos/GHOST.tar" --include "P2/videos/Loom_GAP.tar"
pip install "imageio[ffmpeg]"
python eval/quickstart.py --root ./NoSeam --protocol P2 --summary    # cells and which of them are downloaded
```

`eval/quickstart.py` reads samples straight from the tars, so nothing has to be unpacked:

```python
import sys; sys.path.insert(0, "eval")   # run from the repository root
from quickstart import iter_samples, decode_frames
for s in iter_samples("./NoSeam", "P2", methods=["GHOST"]):
    frames = decode_frames(s)          # list of HxWx3 uint8 RGB frames (one frame for images)
    print(s["key"], s["method"], s["category"], len(frames))
```

## 4. Evaluate a detector

Score every real and fake sample with your detector, one fake probability per video or image, in a CSV with columns
`key,method,score` (keys and method names as in the metadata):

```
key,method,score
new_01450__wLfSLttRS7A_f000516_new_01450,real (N0),0.12
new_01450__wLfSLttRS7A_f000516_new_01450,GHOST,0.97
```

The simplest way is to put your model into `score_image` in `eval/quickstart.py` (a clip score is the mean over 8 evenly
spaced frames by default) and run it; it writes the CSV in this format:

```bash
python eval/quickstart.py --root ./NoSeam --protocol P2 --out scores.csv
python eval/evaluate.py --metadata NoSeam/metadata/P2.csv --scores scores.csv                       # main test set

python eval/quickstart.py --root ./NoSeam --protocol P1 --out scores_p1.csv
python eval/evaluate.py --metadata NoSeam/metadata/P1.csv --scores scores_p1.csv --bootstrap 1000   # aligned set, with 95% intervals
```

`evaluate.py` reports AUC and recall at 1% FPR for every cell, with the negatives of the paper: all four real sets for P2
video cells, `real image` for image cells, and the first 61 frames of the real videos for UniVideo, whose outputs have 61
frames (`quickstart.py` writes these scores as `real first61`). It then prints the group rows of the paper's main table:
head swap and face swap, each split into paste-back and whole-frame video, as means over methods, plus the image editors
as their own group. The paper's Top-4 rows average these numbers over Effort, GenD, VLAForge and GenD-PE.
`--bootstrap N` adds 95% intervals by resampling identities.

## 5. Notes

- Use the files as they are. Real and fake videos went through the same H.264 encoding; re-encoding only one side changes AUC substantially.
- On P1, several real clip names are copies of the same footage; the released real set is already de-duplicated to 689 clips.
- Only `evaluate.py` is needed for the metrics (`pip install numpy`); `quickstart.py` also needs `imageio[ffmpeg]` to decode videos.

## Citation

```bibtex
@misc{wang2026noseam,
      title={NoSeam: Exposing a Detection Gap in Whole-Frame Person Editing},
      author={Yanan Wang and Tianyi Wang and Shengcai Liao and Guangyi Liu and Khaled Shuaib and Xiaodan Liang},
      year={2026},
      eprint={2612.22751},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.22751},
}
```

Yanan Wang and Tianyi Wang contributed equally.

Code in this repository is released under Apache-2.0. The dataset is released separately under the NoSeam Data Research
License (non-commercial research only, no redistribution, no identity misuse, takedown on request); see the dataset card.
Takedown requests: yanan.wang.cs@gmail.com.

---

<a id="中文说明"></a>
# 中文说明

[English](#noseam-exposing-a-detection-gap-in-whole-frame-person-editing) | **中文**

[**论文 (arXiv)**](https://arxiv.org/abs/2612.22751) · [**项目主页**](https://yanan-wang-cs.github.io/NoSeam/) · [**数据集 (HF)**](https://huggingface.co/datasets/yananwang-MBZUAI/NoSeam)

现有的人脸伪造检测器都是在贴回式换脸上训练和测试的：先在局部生成人脸或人头，再贴回真实画面，因此会留下拼接缝。而近期的视频和图像编辑模型会重新生成整帧画面，没有拼接缝。NoSeam 用两种方式编辑同一批真实视频和参考身份，编码方式和真实对照也完全相同，因此可以直接比较两条管线。在换头任务上，29 个检测器中最强的 4 个在 1% 误报率下能检出 67% 的贴回式伪造，但只能检出 22% 的整帧生成伪造。

本仓库包含项目主页（`docs/`）和评测代码（`eval/`）。数据放在 Hugging Face 上，需申请访问，仅限非商业研究使用。NoSeam 是测试集，不附带检测器：你用自己的检测器给样本打分，再用 `eval/evaluate.py` 计算论文中的指标。

## 0. 目录结构

```
eval/evaluate.py     按格子和按组计算 AUC 与 1% 误报率下的召回，负样本与论文一致（只依赖 numpy）
eval/quickstart.py   直接从发布的 tar 读取样本并写出 scores.csv；把你的检测器放进 score_image 即可
docs/                项目主页（GitHub Pages）
```

## 1. 数据集

| 部分 | 内容 | 真实样本 | 编辑样本 |
|---|---|---|---|
| **P2** 主测试集 | 新身份的真实视频，每条换成另一个未见过的身份 | 2,470 条核心 + 7,581 条额外真实负样本 | 8 个贴回式、10 个整帧视频（7 个方法）、4 个整帧图像格子 |
| **P1** 对齐集 | HeadSwapBench 测试集视频；每个编辑方法把人换回原来的人，因此伪造视频与真实视频逐帧对齐 | 689 条，102 个身份 | 8 个贴回式、7 个整帧视频、4 个整帧图像格子；另有不计入分组结果的附加格子：全步数 VACE-14B、2 个人为加缝对照、LivePortrait 表情重演 |
| **训练集** | 论文中训练检测器用的数据：同样的编辑方法作用于 HeadSwapBench 训练身份，与 P1、P2 不重叠 | 2,500 条训练 + 735 条验证，另有经过 VAE 编解码的真实视频 | 完整 NoSeam 配方的 9 组，以及消融实验用的各组 |

- P1/P2 视频保留了源视频的原始音频（源视频有音频时），伪造视频与真实语音口型同步。训练集视频没有音频。
- 每个编辑方法一个不压缩的 tar，文件按视频片段 key 命名，真实样本和伪造样本按文件名对应。
- `metadata/{P1,P2,train}.csv` 列出每个样本的方法、类别（贴回式 / 整帧视频 / 整帧图像 / 真实）、任务、身份和来源语料。
- 训练配方见数据集页面说明。训练时用到的 FF++ 回放数据属于第三方，不包含在内。

## 2. 下载

先在[数据集页面](https://huggingface.co/datasets/yananwang-MBZUAI/NoSeam)申请访问，通过后：

```bash
pip install -U huggingface_hub
hf auth login                      # 使用已获批准的账号
hf download yananwang-MBZUAI/NoSeam --repo-type dataset --local-dir ./NoSeam          # 全部数据（约 80 GB）

# 只下载主测试集
hf download yananwang-MBZUAI/NoSeam --repo-type dataset --local-dir ./NoSeam --include "P2/*" --include "metadata/*"
```

每个匹配规则都要单独写一个 `--include`；写在同一个 `--include` 后面的多个规则不会生效。

## 3. 快速开始

文件不需要任何预处理，每个样本都是可以直接使用的 `.mp4` 或 `.png`。如果想先试用而不下载全部数据，可以只下载 metadata 和三个格子（约 4 GB）：

```bash
git clone https://github.com/Yanan-Wang-cs/NoSeam && cd NoSeam
hf download yananwang-MBZUAI/NoSeam --repo-type dataset --local-dir ./NoSeam \
    --include "metadata/*" --include "P2/videos/real_N0.tar" --include "P2/videos/GHOST.tar" --include "P2/videos/Loom_GAP.tar"
pip install "imageio[ffmpeg]"
python eval/quickstart.py --root ./NoSeam --protocol P2 --summary    # 列出各格子及是否已下载
```

`eval/quickstart.py` 直接从 tar 中读取样本，不需要解包：

```python
import sys; sys.path.insert(0, "eval")   # 在仓库根目录运行
from quickstart import iter_samples, decode_frames
for s in iter_samples("./NoSeam", "P2", methods=["GHOST"]):
    frames = decode_frames(s)          # HxWx3 uint8 RGB 帧列表（图像只有一帧）
    print(s["key"], s["method"], s["category"], len(frames))
```

## 4. 评测检测器

用你的检测器给每个真实和伪造样本打分，每条视频或每张图像一个伪造概率，写成列为 `key,method,score` 的 CSV（key 和方法名与 metadata 一致）：

```
key,method,score
new_01450__wLfSLttRS7A_f000516_new_01450,real (N0),0.12
new_01450__wLfSLttRS7A_f000516_new_01450,GHOST,0.97
```

最简单的做法是把模型放进 `eval/quickstart.py` 的 `score_image`（默认对每条视频均匀取 8 帧求平均）后运行，它会按这个格式写出 CSV：

```bash
python eval/quickstart.py --root ./NoSeam --protocol P2 --out scores.csv
python eval/evaluate.py --metadata NoSeam/metadata/P2.csv --scores scores.csv                       # 主测试集

python eval/quickstart.py --root ./NoSeam --protocol P1 --out scores_p1.csv
python eval/evaluate.py --metadata NoSeam/metadata/P1.csv --scores scores_p1.csv --bootstrap 1000   # 对齐集，附 95% 区间
```

`evaluate.py` 输出每个格子的 AUC 和 1% 误报率下的召回，负样本与论文一致：P2 视频格子用全部四组真实视频，图像格子用 `real image`，UniVideo 的输出只有 61 帧，所以用真实视频的前 61 帧（`quickstart.py` 会把这些分数写成 `real first61`）。之后按论文主表的分组输出：换头和换脸各分贴回式和整帧视频，按方法求平均；图像编辑方法单独成组。论文中的 Top-4 行是这些数字在 Effort、GenD、VLAForge、GenD-PE 四个检测器上的平均。`--bootstrap N` 会按身份重采样，给出 95% 区间。

## 5. 说明

- 请直接使用发布的文件。真实视频和伪造视频经过了相同的 H.264 编码；只对其中一方重新编码会使 AUC 明显变化。
- P1 中有几组真实视频名字不同但内容是同一段素材；发布的真实集已经去重为 689 条。
- 只算指标时只需要 `evaluate.py`（`pip install numpy`）；`quickstart.py` 还需要 `imageio[ffmpeg]` 来解码视频。

<a id="引用与许可"></a>
## 引用与许可

引用格式见英文部分（BibTeX）。Yanan Wang 与 Tianyi Wang 为共同第一作者。

本仓库代码采用 Apache-2.0 许可。数据集单独以 NoSeam Data Research License 发布（仅限非商业研究，禁止再分发，禁止滥用身份，收到请求即下架），详见数据集页面。下架请求请发送至 yanan.wang.cs@gmail.com。
