# HEARTBEAT Task2 双工语音回放

**MiniCPM-o 4.5 + event-aware LoRA + interruption head** for HEARTBEAT Track I / Task 2 Online. The release contains the training, Static/Dynamic replay, alignment and local scoring code for the full-Dev configuration.

本仓库整理的是完成过 **2,000 条 Dev 回放**的配置。模型使用事件加权 LoRA，运行时从音频块预填充的隐藏状态判别是否该让出话轮。让权分数过阈值且模型输出空文本话轮结束时，播放队列丢弃旧话轮尚未播出的音频。

| 全量 Dev 本地指标 | Static | Dynamic | 合计 |
|---|---:|---:|---:|
| 打断后 1 秒内停播 | 126/200 | 156/200 | **282/400（70.5%）** |
| 句中停顿处理通过 | 156/200 | 195/200 | **351/400（87.8%）** |
| 确认在 1 秒内开口 | 8/200 | 6/200 | **14/400（3.5%）** |

停播以事件实际送达时刻为参照，有 13 条待对齐。开口采用原本地回放口径，有 11 条待对齐。官方总分和全量语义均分待判分。口径、样本覆盖率和输出字段见 [RESULTS.md](RESULTS.md)。

## 环境

原实验使用 Python 3.10、单模型单 GPU、BF16 和 NVIDIA L20。语音生成及对齐各用一套 Python 环境。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install torch==2.4.0 torchaudio==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements.txt

python3.10 -m venv .venv-asr
.venv-asr/bin/python -m pip install torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
.venv-asr/bin/python -m pip install -r requirements-asr.txt
```

需要原模型、LoRA、与该 LoRA 匹配的让权头，以及获授权的 HEARTBEAT Task2 数据。代码包提供参考 LoRA 和让权头的 SHA-256 指纹。复核原结果时使用匹配的产物。 [参考产物标识](configs/reference_artifacts.json)

```bash
.venv/bin/hf download openbmb/MiniCPM-o-4_5 \
  --revision fb09628e98b1f55d8d5b863e0eccfcdd11bff499 --local-dir model
.venv/bin/hf download Qwen/Qwen3-ASR-1.7B \
  --revision 7278e1e70fe206f11671096ffdd38061171dd6e5 --local-dir models/Qwen3-ASR-1.7B
.venv/bin/hf download Qwen/Qwen3-ForcedAligner-0.6B \
  --revision c7cbfc2048c462b0d63a45797104fc9db3ad62b7 --local-dir models/Qwen3-ForcedAligner-0.6B
```

`MINICPM_MODEL_DIR` 可指定本机已有的固定版本模型目录。模型目录包含 OpenBMB 的自定义 Python、参考音频与 Token2Wav 资产，推理加载这些本地文件。

## 回放与评分

将 `/path/to/task2/dev` 替换为包含 `static/`、`dynamic/` 的 Dev 目录。将 `weights/adapter` 和 `weights/yield-head.pt` 替换为本机的模型产物路径。

```bash
.venv/bin/python -m heartbeat_minicpm.evaluate prepare \
  --dev-root /path/to/task2/dev --output runs/dev-best

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m heartbeat_minicpm.evaluate replay \
  --output runs/dev-best --subset static --adapter weights/adapter --head weights/yield-head.pt
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m heartbeat_minicpm.evaluate replay \
  --output runs/dev-best --subset dynamic --adapter weights/adapter --head weights/yield-head.pt

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m heartbeat_minicpm.evaluate align \
  --output runs/dev-best --asr-python .venv-asr/bin/python \
  --asr-model models/Qwen3-ASR-1.7B --aligner models/Qwen3-ForcedAligner-0.6B
.venv/bin/python -m heartbeat_minicpm.evaluate score --output runs/dev-best
.venv/bin/python -m heartbeat_minicpm.evaluate export --output runs/dev-best
```

单卡可顺序回放两组。小规模验证可在 `prepare` 加 `--subset static --limit 2`，后续 `replay`、`align`、`score` 同样只选 `static`。完整 ZIP 导出要求每组 1,000 个 ID，对齐仍有缺口时使用 `PARTIAL-ALIGNMENT` 标记。

## 训练参考配置

`prepare_train` 只读取 Train，按首个用户请求的归一化文本分组留出验证会话。基础模型及语音模块冻结，LoRA 更新 LLM 的 `q_proj` 和 `v_proj`。让权头用 Train 上的活跃话轮特征拟合，阈值在分组隔离的校准集上选取。训练、拟合与校准均使用本地数据和模型。

```bash
export HEARTBEAT_TRAIN_DATA=/path/to/task2/train
.venv/bin/python -m heartbeat_minicpm.prepare_train all

CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m heartbeat_minicpm.event_training \
  --output outputs/lora-v2 --max-steps 2000

adapter=outputs/lora-v2/checkpoint-002000/adapter
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m heartbeat_minicpm.yield_training capture --adapter "$adapter"
.venv/bin/python -m heartbeat_minicpm.yield_training train --adapter "$adapter"
```

参考 LoRA 使用 rank 8、alpha 16、学习率 5e-5、梯度累积 4。`--max-steps 2000` 从完整训练调度中保存第 2,000 步。让权头输出为 `outputs/yield-head/yield-head.pt`。重新训练的权重和时间可能受硬件、软件与数据版本影响，原始权重指纹见参考产物配置。

## 上游来源

- 基座与运行资产来自 OpenBMB 固定模型版本。 [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499)
- 数据接口和对齐源自 HEARTBEAT 官方基线。所附上游文件及声明见 [THIRD_PARTY.md](THIRD_PARTY.md)。 [HEARTBEAT Challenge](https://heartbeat-challenge.github.io/) · [官方基线](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline)
