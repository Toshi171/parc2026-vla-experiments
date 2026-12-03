# PARC2026 予選

PARC2026予選Track1の実験記録。SmolVLAとπ0.5を比較し、π0.5のLoRA学習と提出環境への統合を行った。推論では50ステップの生成結果を10ステップずつ実行して再計画し、チャンク境界をまたぐ平滑化を実装した。

## 設定

| 項目 | 設定 |
|---|---|
| モデル | LeRobot版 π0.5 (`lerobot/pi05_libero_finetuned_v044`) |
| 学習データ | LIBERO-plus、40タスク×5エピソード |
| LoRA | r=16、alpha=16、2,000 steps、batch=1、seed=42 |
| 学習対象 | action expertのq/v projection、state/action射影層 |
| 入出力 | 2視点画像・state 8次元・言語指示 → action 7次元 |
| 推論 | 生成長50、実行長10、画像180°回転 |
| 平滑化 | Savitzky–Golay、window=11、polyorder=2、並進・回転6次元 |

## 結果

π0.5 + LoRA + 10ステップごとの再計画で、平滑化の有無を比較したローカル評価。

| 評価条件 | 成功率：平滑化なし → SG11 | RMS Cartesian jerk：平滑化なし → SG11 |
|---|---|---|
| 公開4タスク×3ep | 11/12 → 11/12 | 6.854 → 5.143（25.0%減） |
| 1基本タスクのテクスチャ10変種×2ep | 18/20 → 20/20 | 7.615 → 4.756（37.5%減） |
| 4スイート・28変種×2ep | 41/56 → 40/56 | スイート別に11.1〜23.4%減 |

![平滑化前後の比較](figures/smoothing-comparison.png)

[実験記録](docs/experiments.md) · [比較CSV](results/comparison.csv) · [タスク別記録](evidence/)

## コードと使い方

- [inference/policy.py](inference/policy.py)：モデルロード、観測変換、再計画、境界平滑化
- [train/](train/)：LoRA学習・重みのマージ
- [configs/](configs/)：学習設定・エピソード選定
- [evaluation/](evaluation/)：評価集計・図表生成

保存した評価結果の再集計：

```bash
python3 -B evaluation/compare_recorded.py
python3 -B evaluation/plot_recorded.py  # matplotlibを使用
```

[学習・推論の手順](docs/reproduction.md) · [コードの出典](docs/provenance.md) · [使用モデル・ライブラリ](THIRD_PARTY.md) · [今後やりたいこと](docs/next_steps.md)
