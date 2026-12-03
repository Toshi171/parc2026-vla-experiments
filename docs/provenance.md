# 予選コードの出典と変更内容

整理日：2026-12-02。

## 予選版の特定

予選レポート・予選計画の最終提出記録にある `v6_pi05_lora_sg11_sub.zip` がローカルに残っています。ZIP全体を読み取りSHA-256を再計算し、当時の記録と一致しました。

```text
263e8f9fd7621c5fb3a4a541212d546f1b98097ee4c15ddb52eb171e10d3c35b
```

ZIP内 `policy_server.py` のSHA-256：

```text
3b5dd35bba2dbe272f736222971ed472d33081264e8c8561be5d05e26d576bc6
```

掲載した推論コードは、この予選提出ZIP内の `MyPolicy` から抽出しました。

## 掲載ファイルと原本

| 掲載ファイル | 原本 | 整理時の変更 |
|---|---|---|
| `inference/policy.py` | 予選ZIP内 `policy_server.py` の `MyPolicy` | 運営の抽象基底クラス・HTTP/MsgPack層を除外。モデル参照先をリポジトリルートへ変更。制御処理は保持 |
| `train/run_lora.sh` | 予選コミット `8144c27320477ee0ae69fa8778b8e5ff02ede9f2` の `train/run_v6_lora.sh` | 私用一時パスを同梱選定表へ置換。tokenizerの独自キャッシュ生成処理を除外。W&Bを無効化。既存出力の削除を拒否へ変更 |
| `train/merge_lora.py` | 同コミット `train/merge_v6.py` | 既存出力の削除を拒否へ変更。マージ・キー復元・設定変換処理は保持 |
| `configs/train_config.recorded.json` | 2,000 step保存点の設定 | ローカル絶対パスを置換。それ以外は記録値 |
| `configs/episode_selection.json` | `train/logs/v6_lora_s2000_b1_episodes.json` | 選定インデックスとrevisionを保持 |
| `evidence/*.tasks.json` | 当時のW&Bローカルキャッシュ | タスク別表のみを採用。ユーザー・ホスト等のメタデータは除外 |
| `evaluation/summarize_evaluation.py` | 同予選コミット `train/analysis/upload_eval.py` | 使用済みの指標抽出処理を保持し、W&B送信・アカウント情報を削除、ローカルJSON出力へ変更 |
| `evaluation/compare_recorded.py`, `plot_recorded.py`, `tests/` | 今回追加 | 記録整理時に追加した再集計・図示・軽いテスト |

保存済みtraining stateはstep=2000です。保存設定・重み生成物・提出ZIP・評価表を照合しました。

## 既存機能と参加者による変更

運営テンプレートの `MyPolicy` はランダム行動を返す枠でした。その内部に追加されたモデルロード、観測変換、再計画キュー、平滑化、状態リセットを本リポジトリに含めています。モデルの数式、ニューラルネットの実装、LoRAの実装、評価器本体は第三者の成果です。

## 細部の注意

SG11は最初の10ステップでは系列長が窓幅に足りず、そのまま返します。2チャンク目以降に前チャンク末尾5点を結合して平滑化します。保持する文脈は平滑化後・最終クリップ前の値です。グリッパーは±1へ二値化します。
