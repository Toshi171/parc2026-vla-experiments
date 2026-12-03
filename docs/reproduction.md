# 学習・推論・集計の手順

## 記録の再集計だけ行う

リポジトリルートで次を実行する。モデル・データ・シミュレータ・ネットワークは不要である。

```bash
python3 -B evaluation/compare_recorded.py
python3 -B evaluation/plot_recorded.py
```

前者は標準ライブラリのみ、後者はmatplotlibを使う。保存タスク表22スイート分の平均とsummaryの一致を検証し、CSVとPNGを生成する。ローカル軽量テストは `python -B tests/test_policy_postprocessing.py`。numpyとCPUで利用可能なPyTorchが必要である。

## 依存物の取得を伴う再現

運営評価器のJSON出力が手元にある場合は、当時使用した集計コードのオフライン版も使える：`python3 -B evaluation/summarize_evaluation.py --set t1=path/to/result.json --output summary.json`。結果を新しいJSONファイルに保存する。

以下は予選の保存設定に基づく手順である。

1. [LeRobot公式](https://github.com/huggingface/lerobot)から別環境を準備する。当時は学習0.6.0、推論0.4.4。推論はtransformers 4.53.3の `fix/lerobot_openpi` ブランチ由来である。
2. [π0.5モデル](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)の利用条件を読み、revision `8e174154ef5f6c60a8da12ae99c303d8963138c1` を `model_weights/pi05_libero/` に取得する。LoRA学習のベース重みとして使う。
3. [公式PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224)の条件に同意し、正規の取得手段でトークナイザを入手する。推論コードの `model_weights/paligemma_tokenizer/` に配置し、学習側は公式IDでオフライン解決できる正規キャッシュを準備する。
4. [データ配布元](https://huggingface.co/datasets/lerobot/libero_plus)で利用条件を確認し、revision `f3f49f426d75030177b18778374005bc12ccd588` を準備する。条件が明確でない部分は提供元への確認が必要である。
5. `configs/episode_selection.json` の200件を使い、`train/run_lora.sh` の設定で学習する構成である。ランナーは `venv_train/bin/lerobot-train` を想定している。`train/merge_lora.py <run_name>` は保存adapterをベースへマージし、0.4.4で扱えない設定フィールドを除く。出力先には新規ディレクトリを指定する。
6. 生成したmergedチェックポイントを推論側 `model_weights/pi05_libero/` に配置し、入力・正規化・重みロードを検証する。提出構成ではLoRAマージ済み重みを使用する。

## 提出構成

予選時は `policy_server.py`、`requirements.txt`、LeRobot / transformersの同梱ソース、mergedチェックポイント、tokenizerをZIP化していた。掲載コードは `MyPolicy` の実装である。

採点を再現するには、正規に取得した運営配布環境で、テンプレートの `MyPolicy` に本リポジトリの実装を組み込む。BasePolicyの継承と、当該ファイル位置に応じたモデルパスを復元する。配布環境は参加者向けの運営案内から取得する。`configs/submission-requirements.txt` は当時の同梱方式を前提とした依存関係の記録である。

## 評価条件を復元する

公開4タスクは各3ep、spatial軽量セットは登録順先頭10件（今回の表では1基本タスクのtable変種）×2epであった。28変種セットは同梱 `evidence/*.tasks.json` の `omni_*` 行にタスク名が残っている。その名前集合を固定して各2epで比較する。初期状態は運営評価環境の設定に合わせる。

記録整理時には、Python・シェルの静的確認、保存表の再集計、CPUでの後処理テストを実施した。
