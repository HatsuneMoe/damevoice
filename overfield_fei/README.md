# OverField · 菲的中文语音

这个目录整理了 `damevoice_overfield` 的两套流程。给一段对白或歌曲换成菲的音色，用 Applio。让菲按新台词说话，用 GPT-SoVITS v2Pro。原始音频、逐句台词、训练清单和模型权重由使用者从自己的 Drive 提供。

| 想做什么 | 入口 |
| --- | --- |
| 在 CPU 上检查语音包，导出候选训练集 | [语料初筛 · Colab](https://colab.research.google.com/github/HatsuneMoe/damevoice/blob/main/overfield_fei/colab/audio_audit.ipynb) |
| 对同一句对白试听多个 Applio 权重 | [Applio 对听 · Colab](https://colab.research.google.com/github/HatsuneMoe/damevoice/blob/main/overfield_fei/colab/applio_listen.ipynb) |
| 用自己的 ZIP 和清单训练 GPT-SoVITS | [GPT-SoVITS 训练 · Colab](https://colab.research.google.com/github/HatsuneMoe/damevoice/blob/main/overfield_fei/colab/gpt_sovits_train.ipynb) |
| 转换整首歌，保留伴奏并导出 MP3 | [applio/convert.py](applio/convert.py) |
| 用固定参考音合成台词，和留出原声盲听 | [gpt_sovits/synthesize.py](gpt_sovits/synthesize.py) · [evaluation/blind_listen.py](evaluation/blind_listen.py) |

## 训练记录

| 模型 | 数据和 batch | 本项目的检查点 |
| --- | --- | --- |
| Applio，40 kHz，HiFi-GAN | 1,290 段，切成 3,742 段，batch 8，每轮 470 步 | 第 21、42、64 轮，分别为 9,870、19,740、30,080 步。歌曲转换沿用 19,740 步作比较基准 |
| SoVITS v2Pro（S2） | 1,227 段中文，约 2 小时 13 分，batch 8，每轮 157 步 | 第 8 轮 1,256 步，第 19 轮 2,983 步。对白对比从 1,256 步开始 |
| GPT（S1） | 同一份清单，经上游音素过滤后为 1,226 段，batch 8，每轮 38 次优化器更新 | 第 10、15、20 轮。第 15 轮累计 570 次更新，追加 5 轮后累计 760 次 |

初筛按 20 毫秒窗口计算低电平占比。全静音、重复、校验失败，以及**短于 0.7 秒且至少一半时长低于 −50 dBFS**的片段先排除。较轻的声音或单一指标异常进入复听。验证和测试语音单独留出。Applio 不使用台词文本，GPT-SoVITS 需要音频和逐句文本准确对应。

## Applio 训练和歌曲转换

以下命令在 Linux 或 Colab 终端运行，示例假定本仓库在 `/content/damevoice`。准备好匹配的 CUDA PyTorch 环境、Git、curl 和带 MP3 编码器的 FFmpeg。两套模型的依赖版本不同，请使用独立环境。

```bash
FEI=/content/damevoice/overfield_fei
APP=/content/Applio
git clone https://github.com/IAHispano/Applio.git "$APP"
git -C "$APP" checkout --detach b04a24baec709cbfac1e4bb9e960dde730906b62
python -m pip install -r "$APP/requirements-engine.txt" demucs==4.0.1
python "$FEI/applio/setup_assets.py" "$APP"
```

从初筛笔记本取得 `fei_applio_v1_train.zip` 后解到运行时。脚本用实际分桶采样器计算每轮步数，在单卡上提取 ContentVec 和 RMVPE 特征并训练。`--export` 把三个目标权重复制到指定目录。训练日志、中间权重和切片位于 Applio 工作目录下的 `logs/fei_overfield_v1/`。用 TensorBoard 打开该目录可查看训练曲线。

```bash
unzip /content/fei_applio_v1_train.zip -d /content/fei-input
WEIGHTS=/content/drive/MyDrive/damevoice_overfield/fei_applio_weights
python "$FEI/applio/train.py" "$APP" /content/fei-input/audio --export "$WEIGHTS"
python "$FEI/applio/convert.py" "$APP" "$WEIGHTS/fei_overfield_v1_42e_19740s.pth" \
  /content/song.mp3 /content/song-fei.mp3
```

如果输入来自可公开访问的 B 站视频，可以先用 `yt-dlp -f bestaudio -x --audio-format mp3 -o '/content/song.%(ext)s' 视频链接` 取得源音频。

转换脚本用 Demucs 分离人声，把转换后的人声按活跃段匹配音量，再混回立体声伴奏，输出 48 kHz、320 kbps MP3。默认移调为 0，索引混合为 0，保护系数为 0.33。已经是干声的输入可加 `--dry`。项目偏好用 ZeroGPU 做推理，这里提供可供 GPU 运行时调用的脚本，仓库没有部署托管服务。

## GPT-SoVITS 训练和续训

Colab 笔记本包含初版训练的完整顺序。在自己的环境运行时，先准备含 PyTorch、torchaudio 和 FFmpeg 的运行时，再执行以下命令。`ARCHIVE` 是内含音频的 ZIP，`MANIFEST` 是对应的 UTF-8 文本，每行格式为 `包内音频路径|说话人|zh|准确台词`。文件名去扩展名后须唯一。把示例路径改为实际位置。

```bash
FEI=/content/damevoice/overfield_fei
GSV=/content/GPT-SoVITS
WORK=/content/fei-gsv-work
OUT=/content/drive/MyDrive/damevoice_overfield/fei_gsv_weights
ARCHIVE=/content/drive/MyDrive/damevoice_overfield/菲_中文语音文本数据集_20261201/fei-zh-audio-text.zip
MANIFEST=/content/drive/MyDrive/damevoice_overfield/菲_GPT-SoVITS_中文初版.list
git clone https://github.com/bilibili/GPT-SoVITS.git "$GSV"
git -C "$GSV" checkout --detach 6d51ffceafbf240145619af4c92408a6e54b7924
python -m pip install -r "$FEI/gpt_sovits/requirements-colab.txt"
python "$FEI/gpt_sovits/setup_assets.py" "$GSV"
python "$FEI/gpt_sovits/prepare.py" "$GSV" "$ARCHIVE" "$MANIFEST" "$WORK"
python "$FEI/gpt_sovits/train.py" s2 "$GSV" "$WORK" "$OUT"
python "$FEI/gpt_sovits/train.py" gpt "$GSV" "$WORK" "$OUT"
```

**继续 SoVITS 到第 19 轮**需要同次第 8 轮的 G、D 完整训练检查点和优化器状态。保留 `$WORK/logs_s2_v2Pro/`，或把备份恢复到该目录，并使用同一批准备好的特征。**继续 GPT 到第 20 轮**使用第 15 轮导出的推理权重，重新初始化 ScaledAdam，沿用有效学习率 0.002 和采样轮次偏移。本命令复现菲这份数据的 570 + 190 次更新。

```bash
python "$FEI/gpt_sovits/train.py" s2-e19 "$GSV" "$WORK" "$OUT"
python "$FEI/gpt_sovits/train.py" gpt-e20 "$GSV" "$WORK" "$OUT" \
  --parent "$OUT/fei_zh_v2Pro-e15.ckpt"
```

关闭 Colab 前，核对 Drive 中的推理权重。如果计划跨会话续训，一并备份工作目录中的完整训练状态。临时切片、特征和试听可保留在运行时，完成后断开并删除付费运行时。

## 留出对白对听

选一段清楚的参考对白和准确转写，另选有原声、未进训练集的台词。把要合成的台词逐行写进 `heldout.txt`。固定参考音、文本、种子和一个模型，一次只替换另一个模型。以下命令对比两个 SoVITS 检查点，想比较 GPT 时则固定 SoVITS。

```bash
for ITEM in e8_s1256 e19_s2983; do
  python "$FEI/gpt_sovits/synthesize.py" "$GSV" "$OUT/fei_zh_v2Pro-e15.ckpt" \
    "$OUT/fei_zh_v2Pro_${ITEM}.pth" /content/reference.wav /content/heldout.txt \
    "/content/listen/$ITEM" --prompt "换成参考音频的准确台词"
done
python "$FEI/evaluation/blind_listen.py" --original /content/heldout-original-001.wav \
  --take e8 /content/listen/e8_s1256/001.wav --take e19 /content/listen/e19_s2983/001.wav \
  --output /content/listen/001-blind.wav
```

盲听文件先播原声，随后以打乱顺序播放电平匹配的模型样本。同名 `.key.json` 记录顺序和起始秒数。判断轻声、字头抖动与句尾收音时，可以先记下听感再打开答案。
