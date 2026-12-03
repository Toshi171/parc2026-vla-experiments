# 再現手順（公開整理版は全体実行未検証）

## 記録の再集計だけ行う

リポジトリリポジトリルートで次を実行します。モデル・データ・シミュレータ・ネットワークは不要です。

```bash
python3 -B evaluation/compare_recorded.py
python3 -B evaluation/plot_recorded.py
```

前者は標準ライブラリのみ、後者はmatplotlibを使います。保存タスク表22スイート分の平均とsummaryの一致を検証し、CSVとPNGを生成します。ローカル軽量テストは `python -B tests/test_policy_postprocessing.py`。numpyとCPUで利用可能なPyTorchが必要で、モデルのロード・推論はしません。

## 依存物の取得を伴う再現

運営評価器のJSON出力が手元にある場合は、当時使用した集計コードのオフライン版も使えます：`python3 -B evaluation/summarize_evaluation.py --set t1=path/to/result.json --output summary.json`。既存出力は上書きせず、通信もしません。

以下は手順の整理であり、今回の作業では取得・学習・推論を実行していません。

1. [LeRobot公式](https://github.com/huggingface/lerobot)から別環境を準備します。当時は学習0.6.0、推論0.4.4。推論はtransformers 4.53.3の `fix/lerobot_openpi` ブランチ由来で、通常版との互換性を仮定しません。版の詳細は元配布物の記録であり、現行環境でのインストール成功を保証しません。
2. [π0.5モデル](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)の利用条件を読み、revision `8e174154ef5f6c60a8da12ae99c303d8963138c1` を `model_weights/pi05_libero/` に取得します。LoRAマージ済みの提出重みとは異なります。
3. [公式PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224)の条件に同意し、正規の取得手段でトークナイザを入手します。推論コードの `model_weights/paligemma_tokenizer/` に配置し、学習側は公式IDでオフライン解決できる正規キャッシュを準備します。元提出物で使われたミラーを取得手順として推奨しません。
4. [データ配布元](https://huggingface.co/datasets/lerobot/libero_plus)で利用条件を確認し、revision `f3f49f426d75030177b18778374005bc12ccd588` を準備します。条件が明確でない部分は提供元への確認が必要です。本リポジトリにはデータを同梱しません。
5. `configs/episode_selection.json` の200件を使い、`train/run_lora.sh` の設定で学習する構成です。ランナーは `venv_train/bin/lerobot-train` を想定しています。`train/merge_lora.py <run_name>` は保存adapterをベースへマージし、0.4.4で扱えない設定フィールドを除きます。既存出力は上書きしません。この2段階は計算資源を使うため、公開整理の検証対象外です。
6. 生成したmergedチェックポイントを推論側 `model_weights/pi05_libero/` に配置し、入力・正規化・重みロードを検証します。単に公式ベースを置いただけでは掲載した提出構成になりません。

## 提出構成

予選時は `policy_server.py`、`requirements.txt`、LeRobot / transformersの同梱ソース、mergedチェックポイント、tokenizerをZIP化していました。本リポジトリでは参加者による `MyPolicy` の実装を抽出し、運営テンプレートのサーバー部分は含めていません。

採点を再現するには、正規に取得した運営配布環境で、テンプレートの `MyPolicy` に本リポジトリの実装を組み込みます。BasePolicyの継承と、当該ファイル位置に応じたモデルパスを復元してください。配布環境の入手案内は参加者向けの運営経路で確認し、内部URLを公開しません。`configs/submission-requirements.txt` は当時の同梱方式を前提とする記録であり、単独での完全なインストール手順ではありません。

## 評価条件を復元する

運営評価器は今回コピーしていません。公開4タスクは各3ep、spatial軽量セットは登録順先頭10件（今回の表では1基本タスクのtable変種）×2epでした。28変種セットは同梱 `evidence/*.tasks.json` の `omni_*` 行にタスク名が残っています。その名前集合を固定して各2epで比較します。名前だけでは初期状態の完全復元を保証できません。

運営環境を利用できない第三者も、本リポジトリのコード・設定・保存表・集計処理はレビューできます。全体実行可能なスタンドアロン配布とは区別します。
