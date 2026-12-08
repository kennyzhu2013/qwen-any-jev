# 归档脚本

这些脚本对应已关闭、不采用的实验，保留下来作审计用；现役管线不读取它们的产物。

- `probe_41high.py`：旧 gold 上的 4.1 专用头，已由 `eval/probe_41high_v2.py` 取代。
- `combine_41_main.py`：4.1 头 + 主头的二维 OR 网格（`runs/v2/combine_41_main.json`），最终的影子配置没有采用。
- `triage_clearability.py`：clearability 头的 dev 干跑（`runs/v2/triage_clearability.json`），结论是不采用。

从仓库根目录运行，例如 `python eval/archive/combine_41_main.py --help`。
