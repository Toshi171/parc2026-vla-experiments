# 予選の実験記録

## モデルと学習

SmolVLA系の学習・推論条件を試した後、π0.5へ切り替え、action expertを中心にLoRA学習を行いました。

最終構成は200エピソード、2,000 steps、batch=1、bf16、AdamW、lr=3e-4→3e-5、warmup=100、seed=42です。画像拡張は無効にしました。[学習設定](../configs/train_config.recorded.json)と[エピソード選定表](../configs/episode_selection.json)に設定を残しています。

## 評価結果

SmolVLA、π0.5ベース、π0.5+LoRA、SG11追加の4構成を比較しました。数値は当時保存したタスク別表とsummaryに基づきます。

| 評価条件 | 比較 | 結果 |
|---|---|---|
| 公開T1：4タスク×3ep | LoRA n10 → SG11追加 | 成功率11/12 → 11/12、RMS Cartesian jerk 25.0%減 |
| spatial軽量セット：1基本タスクの背景テクスチャ10変種×2ep | LoRA n10 → SG11追加 | 成功率18/20 → 20/20、jerk 37.5%減 |
| Omni：spatial / object / goal / long各7変種×2ep、計56ep | LoRA n10 → SG11追加 | 成功率41/56 → 40/56 |
| 同Omniセット | π0.5ベースn10 → LoRA n10 | 平均成功率76.8% → 73.2% |

Omniの各スイートのjerk減少率は、spatial 22.3%、object 17.8%、goal 23.4%、long 11.1%でした。SG11で動作は滑らかになり、longでは成功が1エピソード相当減りました。LoRAの追加でも、このセットでは成功率が低下しました。

元スイープの環境seedは42、推論コードのreset時seedは20260814です。タスク名と集計値は[比較CSV](../results/comparison.csv)と `evidence/*.tasks.json` に保存しています。

## その他の試行

当時の実験メモには、実行長n50からn10への変更による改善、WarmPrior風の推論時ノイズ変更と時間アンサンブルでの劣化、OpenVLA-OFT統合の不調が残っています。これらはメモに基づく振り返りです。WarmPrior風の試行では推論時のノイズを変更しました。

## 振り返り

短い間隔での再計画とチャンク境界の平滑化を組み合わせ、成功率と動作の滑らかさを確認しました。評価条件によって成功率への影響が変わるため、タスク別の結果を見て構成を選ぶことが重要でした。
