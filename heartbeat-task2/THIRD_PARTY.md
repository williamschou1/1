# Third-party sources

- `third_party/heartbeat_eval/` contains `data_io.py` and the selected `eval` preparation and ASR files from the HEARTBEAT baseline at revision `9065e1bc0aa7664823ccec5f6062fe09111d384b`. The upstream [LICENSE](third_party/heartbeat_eval/LICENSE) and [NOTICE](third_party/heartbeat_eval/NOTICE) are included. [Upstream repository](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline)
- `heartbeat_minicpm/replay.py` adapts the baseline replay design to add a software playback FIFO, maintain wall-clock evidence, and discard pending PCM when the learned interruption head and an empty-text turn EOS agree.
- The external OpenBMB and Qwen model artifacts are distributed by their respective publishers. [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) · [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
