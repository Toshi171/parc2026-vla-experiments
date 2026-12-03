# 使用モデル・ライブラリ・データ

公式表示の確認日：2026-12-02。

| 使用したもの | 出典・利用条件 | 用途 |
|---|---|---|
| π0.5 | [モデル配布元](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)、[Gemma Terms](https://ai.google.dev/gemma/terms) | 操作生成の基盤モデル |
| PaliGemma tokenizer | [Google公式配布](https://huggingface.co/google/paligemma-3b-pt-224)、Gemmaの利用条件 | 言語指示のトークン化 |
| LeRobot | [公式リポジトリ・LICENSE](https://github.com/huggingface/lerobot/blob/main/LICENSE)、Apache-2.0と派生部分の通知 | モデル実装、学習、LoRA |
| transformers | [LICENSE](https://github.com/huggingface/transformers/blob/main/LICENSE)、Apache-2.0 | モデルの依存ライブラリ |
| LIBERO-plus | [公式リポジトリ](https://github.com/sylvestf/LIBERO-plus)、[学習データ配布元](https://huggingface.co/datasets/lerobot/libero_plus) | 追加学習データと評価タスク |
| 運営配布環境 | PARC2026予選の自己評価キット・サーバーテンプレート | 提出インターフェースと評価 |
| SmolVLA / LoRA / Savitzky–Golay | 既存モデル・手法 | モデル比較、適応学習、行動の平滑化 |

担当した内容はモデルの適用、学習設定、推論への統合、再計画・境界平滑化、実験と評価です。[コードの変更内容](docs/provenance.md)に詳細を記録しています。

依存物は各配布元から取得します。利用条件は各提供元のライセンス・規約を参照してください。LIBERO-plusのデータおよび運営配布物の再配布条件は提供元への確認が必要です。
