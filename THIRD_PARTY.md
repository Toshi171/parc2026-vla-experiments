# 出典と配布物の扱い

確認日：2026-12-02。ここでは公式表示と本リポジトリでの扱いを記録します。公開許諾を新たに取得した記録ではありません。

| 資産 | 出典・確認内容 | 本リポジトリでの扱い |
|---|---|---|
| π0.5基盤重み | [配布カード](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)はGemma表記。[Gemma Terms](https://ai.google.dev/gemma/terms)参照 | 重み・LoRA adapterとも非同梱。公式取得手順へ置換 |
| PaliGemma tokenizer | [Google公式配布](https://huggingface.co/google/paligemma-3b-pt-224)、Gemma条件・アクセス手続き | 非同梱。ミラーによる取得・再配布を引き継がない |
| LeRobot | [LICENSE](https://github.com/huggingface/lerobot/blob/main/LICENSE)、Apache-2.0と派生部分の通知 | 本体をコピーせず依存として参照 |
| transformers | [LICENSE](https://github.com/huggingface/transformers/blob/main/LICENSE)、Apache-2.0 | 本体・dist-infoとも非同梱。当時使用したforkの版を記録 |
| LIBERO-plus | [公式リポジトリ](https://github.com/sylvestf/LIBERO-plus)、[学習データ](https://huggingface.co/datasets/lerobot/libero_plus) | 参照ページでは明確なデータ再配布条件を確認できず、本体・データ・描画動画を保留。LIBERO由来の条件だけで全体の再配布可能性を判断しない |
| 運営環境・サーバーテンプレート | ローカル自己評価キットと `submission_template/policy_server.py` | 再公開条件が未確認。評価器、テンプレートHTTP層、Dockerfile等を非同梱 |
| SmolVLA / ACT / LoRA / Savitzky–Golay | 既存モデル・既存手法 | 独自発明と表現しない。参加者による適用・調整・実験を区別 |
| レポート・論文 | 当時の本人レポートと参照文献 | 本人レポートから事実を再記述。氏名欄・PDF・配布資料は非同梱 |

このリポジトリでは、基盤モデル・ライブラリ・データ・運営配布物を一括したライセンスを付与していません。各第三者資産の利用条件はそれぞれの提供元に従います。
