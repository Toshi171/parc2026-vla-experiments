# PARC2026予選：VLAの適応学習と推論時制御

画像・ロボット状態・言語指示から操作を生成するVLAを、PARC2026予選Track1のシミュレーション課題に適用しました。SmolVLAとπ0.5を比較し、π0.5のLoRA学習、提出環境への統合、短い間隔での再計画と動作の平滑化に取り組みました。

**主な工夫は、50ステップの生成チャンクを10ステップずつ実行して再計画し、チャンク境界をまたいで平滑化することです。** 公開4タスクのローカル評価では、平滑化前後で成功率11/12を維持し、動作の急激な変化を表すjerkの指標を約25%低減しました。一方、より広い28変種の評価では成功率がわずかに低下しており、条件ごとの結果を分けて示します。

## 取り組んだ内容

- **モデル選定・追加学習**：SmolVLAとπ0.5を比較し、40タスク×5エピソードを使ったπ0.5のLoRA学習を実施。
- **推論の実装・統合**：画像と状態の形式を学習時の入力に合わせ、重みの厳密なロード、再計画キュー、境界をまたぐ平滑化、エピソード間の状態リセットを実装。
- **比較・採否判断**：成功率と滑らかさを同じ評価条件で比較し、改善だけでなく性能が下がった条件も記録。

基盤モデルと学習ライブラリは既存のπ0.5・SmolVLA・LeRobotを利用しています。LoRAやSavitzky–Golay自体の提案ではなく、課題への適用・統合・実験が本成果の範囲です。[コードの出典と変更範囲](docs/provenance.md)に詳細を記載しています。

## 結果：平滑化なし／ありの比較

いずれも **π0.5 + LoRA + 10ステップごとの再計画**。同一のタスク集合で平滑化（SG11）の有無を比較した、保存済みローカル評価です。

| 評価条件 | 平滑化なし | SG11あり |
|---|---:|---:|
| 公開4タスク×3ep：成功率 | 11/12（91.7%） | 11/12（91.7%） |
| 同 RMS Cartesian jerk | 6.854 | 5.143（25.0%減） |
| 1基本タスクのテクスチャ10変種×2ep：成功率 | 18/20（90.0%） | 20/20（100.0%） |
| 同 RMS Cartesian jerk | 7.615 | 4.756（37.5%減） |
| 4スイート・28変種×2ep：平均成功率 | 41/56（73.2%） | 40/56（71.4%） |

![平滑化前後の比較](figures/smoothing-comparison.png)

28変種ではlongスイートで1エピソード相当低下しています。小規模な評価であり、統計的有意差や未知条件での一般化は未検証です。jerkは元評価器の記録値を相対比較しています。

根拠：[平滑化なし](evidence/pi05_lora_n10.json)／[SG11あり](evidence/pi05_lora_n10_sg11.json)／[全比較CSV](results/comparison.csv)。保存されたタスク別表から再集計し、summaryとの一致を確認しています。モデル間比較と不採用の試行は[実験概要・限界](docs/experiments.md)にまとめました。

## 予選最終構成

| 項目 | 設定 |
|---|---|
| 基盤モデル | LeRobot版 `lerobot/pi05_libero_finetuned_v044` |
| 追加学習 | LIBERO-plusの200エピソード、LoRA r=16 / alpha=16、2,000 steps、batch=1、seed=42 |
| 主な学習対象 | action expertのq/v projectionとstate/action射影層。VLM本体は凍結 |
| 入力・出力 | 2視点画像、state 8次元、言語指示 → 操作7次元 |
| 推論 | 生成長50、実行長10。画像180°回転 |
| 平滑化 | Savitzky–Golay：window=11、polyorder=2、並進・回転6次元のみ。グリッパーは非平滑 |

[保存済み学習設定](configs/train_config.recorded.json)と[training state](evidence/training_step.json)、予選提出ZIPから抽出した[推論実装](inference/policy.py)を収録しています。現在の本選向けstage版ではなく、予選提出版を採用しています。

## 実装・記録を見る

| 内容 | ファイル |
|---|---|
| 再計画・境界平滑化・観測変換 | [inference/policy.py](inference/policy.py) |
| LoRA学習・マージ | [train/run_lora.sh](train/run_lora.sh)、[train/merge_lora.py](train/merge_lora.py) |
| 当時の評価集計をローカル出力へ変更したコード | [evaluation/summarize_evaluation.py](evaluation/summarize_evaluation.py) |
| 保存表の再集計・図表生成 | [evaluation/compare_recorded.py](evaluation/compare_recorded.py)、[evaluation/plot_recorded.py](evaluation/plot_recorded.py) |
| 再現手順・出典 | [再現手順](docs/reproduction.md)、[第三者資産](THIRD_PARTY.md) |

モデル重み・トークナイザ・データセット・運営配布環境は同梱していません。公開整理版は静的確認と軽いテストまでを実施し、全体推論・学習の再実行はしていません。予選モデルの推論動画は未掲載です。データセットのデモ動画とは区別しています（[動画について](media/README.md)）。
