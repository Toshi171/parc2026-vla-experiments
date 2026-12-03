"""予選提出ZIPの参加者実装 MyPolicy を抽出した閲覧用コード。
運営テンプレートの BasePolicy / HTTP・MsgPack 層は含まない。
変更点は docs/provenance.md。モデルをロードせず import できる。
"""
import os
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

class MyPolicy:
    # 公開整理時にパスだけ変更。重み・トークナイザは公式から別途取得する。
    CKPT_DIR = Path(__file__).resolve().parent.parent / "model_weights" / "pi05_libero"
    TOKENIZER_DIR = Path(__file__).resolve().parent.parent / "model_weights" / "paligemma_tokenizer"

    EXEC_N = int(os.environ.get("CHUNK_EXEC_N", "10"))
    ROTATE_180 = os.environ.get("ROTATE_180", "1") not in ("0", "false", "False", "")
    # WarmPrior(v3_smooth/v4 で実証済み): flow の出発ノイズを直近チャンクの action に引き寄せる
    NOISE_PRIOR_W = float(os.environ.get("NOISE_PRIOR_W", "0"))
    # 時間アンサンブル(ACT 方式): 過去チャンクとの重み付き平均で滑らかさを底上げ
    TEMPORAL_ENSEMBLE_M = float(os.environ.get("TEMPORAL_ENSEMBLE_M", "0"))
    # Savitzky-Golay 平滑（次元0..5、gripper除く）。0=無効、有効時は正の奇数。
    SAVGOL_W = int(os.environ.get("SAVGOL_W", "11"))
    if SAVGOL_W and (SAVGOL_W < 3 or SAVGOL_W % 2 == 0):
        raise ValueError(f"SAVGOL_W は3以上の奇数を指定してください: {SAVGOL_W}")

    def __init__(self):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        self._torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # config.json はチェックポイント同梱のものをそのままローカルロード（外部通信なし）。
        cfg = PreTrainedConfig.from_pretrained(str(self.CKPT_DIR))
        cfg.device = device
        # チェックポイントの config.json は学習時設定 (compile_model=True,
        # compile_mode="max-autotune") を引き継いでいるが、採点ハーネスは
        # /act 1リクエストごとに厳しいタイムアウトを課す実行時サーバーであり、
        # 初回 torch.compile の autotune 探索だけで GPU メモリを使い切りかけた上
        # 数分〜かかることを実機で確認した。推論のみの用途では不要なため無効化する。
        cfg.compile_model = False
        # 画像キー名を config から宣言順で取得（checkpoint により image/image2 か
        # front/wrist かが異なる。_make_batch で [正面, 手首] の順に割り当てる）。
        self.image_keys = list(cfg.image_features.keys())
        print(f"[v6] image feature keys: {self.image_keys}")

        # PI05Policy.from_pretrained（lerobot 側の実装）は state_dict を
        # strict=True でロードし、失敗したら例外を握りつぶして「重み無し」の
        # モデルを黙って返してしまう。実際に試すと、このチェックポイントは
        # missing key: ...language_model.embed_tokens.weight で必ず失敗する。
        # 原因は safetensors 保存時の重み共有デデュープ:
        # PaliGemma は tie_word_embeddings で embed_tokens と lm_head が同一
        # テンソルのため、safetensors.torch.save_model は重複排除して
        # embed_tokens 側を書き出さず、ヘッダーの __metadata__ に
        # {embed_tokens_key: lm_head_key} という別名対応表だけを残す
        # （model.safetensors のヘッダーで実際に確認済み）。
        # これを知らずに from_pretrained を使うと、テキスト/離散化stateトークンの
        # 埋め込みがランダム初期化のまま推論することになり致命的なので、
        # ここでは自前でロードして安全性を検証する。
        self.policy = PI05Policy(cfg)

        import json as _json
        from safetensors.torch import load_file as _load_safetensors

        ckpt_file = self.CKPT_DIR / "model.safetensors"
        state_dict = _load_safetensors(str(ckpt_file))
        with open(ckpt_file, "rb") as f:
            header_len = int.from_bytes(f.read(8), "little")
            header = _json.loads(f.read(header_len))
        shared_aliases = header.get("__metadata__", {}) or {}
        restored = []
        for missing_key, source_key in shared_aliases.items():
            if missing_key not in state_dict and source_key in state_dict:
                state_dict[missing_key] = state_dict[source_key]
                restored.append(missing_key)
        if restored:
            print(f"safetensors 重み共有デデュープを復元: {restored}")

        fixed_state_dict = self.policy._fix_pytorch_state_dict_keys(state_dict, cfg)
        remapped_state_dict = {
            (k if k.startswith("model.") else f"model.{k}"): v for k, v in fixed_state_dict.items()
        }
        # strict=True のまま例外を握りつぶさず、失敗したら即座に落とす
        # （黙って未初期化の重みで動かす事故を避ける）。
        missing_keys, unexpected_keys = self.policy.load_state_dict(remapped_state_dict, strict=True)
        assert not missing_keys and not unexpected_keys, (
            f"state_dict のロードに失敗: missing={missing_keys} unexpected={unexpected_keys}"
        )
        print("model.safetensors: 全キーのロードを確認 (missing/unexpected 無し)")

        self.policy.eval().to(device)

        # make_pre_post_processors に pretrained_path を渡すと、チェックポイント同梱の
        # policy_preprocessor.json / policy_postprocessor.json（normalizer/unnormalizer の
        # safetensors 込み）をそのままロードする経路になる（lerobot/policies/factory.py）。
        # tokenizer_processor はゲート付き google/paligemma-3b-pt-224 の代わりに、
        # 同梱のローカルトークナイザ (model_weights/paligemma_tokenizer) を使うよう上書きする。
        self.pre, self.post = make_pre_post_processors(
            cfg,
            str(self.CKPT_DIR),
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(self.TOKENIZER_DIR)},
                "device_processor": {"device": device},
            },
        )

        self.instruction = ""
        self._buffer: list[np.ndarray] = []  # 非正規化済み action の実行待ち列
        self._last_action = np.zeros(7, dtype=np.float32)
        self._last_chunk_tail_norm = None  # WarmPrior 用: 直近チャンク末尾（正規化空間）

        # 時間アンサンブル: 過去チャンク履歴 [(t0, actions(T,7) 正規化前の実 action), ...]
        # 新しいものほどリストの末尾（新しい順に走査するので順序自体は問わない）。
        self._chunk_history: list[tuple[int, np.ndarray]] = []
        self._ensemble_maxlen = max(1, -(-cfg.chunk_size // max(self.EXEC_N, 1)))  # ceil
        self._step = 0  # グローバル実行ステップカウンタ（reset で 0 に戻る）

        # Savitzky-Golay: 窓幅ぶんのハット行列を一度だけ計算しておく
        self._savgol_H = self._savgol_coeffs(self.SAVGOL_W, 2) if self.SAVGOL_W else None
        self._savgol_ctx = np.zeros((0, 6), dtype=np.float64)  # 直前実行末尾の文脈（境界をまたぐ平滑用）

        self._warmup()

    @staticmethod
    def _savgol_coeffs(window: int, polyorder: int) -> np.ndarray:
        """Savitzky-Golay のハット行列 H (window x window)。

        y_smooth[i] = H[rel] @ y_window は、中心位置に限らず境界での
        非対称窓（scipy の mode='interp' 相当）にも使えるよう、
        任意の相対位置 rel の行を用意しておく。
        """
        half = window // 2
        x = np.arange(-half, half + 1, dtype=np.float64)
        A = np.vander(x, polyorder + 1, increasing=True)  # (window, polyorder+1)
        # ハット行列 H = A (A^T A)^-1 A^T: window 個の観測から window 個の平滑値を得る
        H = A @ np.linalg.pinv(A.T @ A) @ A.T
        return H

    def _savgol_filter_1d(self, y: np.ndarray) -> np.ndarray:
        """1次元配列 y に Savitzky-Golay を適用（端は窓をシフトして同サイズを維持）。"""
        window = self.SAVGOL_W
        L = y.shape[0]
        if L < window:
            return y.copy()
        half = window // 2
        out = np.empty(L, dtype=np.float64)
        for i in range(L):
            start = min(max(i - half, 0), L - window)
            rel = i - start
            out[i] = self._savgol_H[rel] @ y[start:start + window]
        return out

    def _ensemble_segment(self, t0: int, n: int) -> np.ndarray:
        """グローバルステップ t0..t0+n-1 の次元0..5 を保持チャンク群の重み付き平均で算出。"""
        m = self.TEMPORAL_ENSEMBLE_M
        result = np.zeros((n, 6), dtype=np.float64)
        weight_sum = np.zeros((n,), dtype=np.float64)
        # 新しい順（履歴は生成順=古い順に並んでいるので逆順に走査）に age=0,1,2,...
        for age, (c_t0, c_actions) in enumerate(reversed(self._chunk_history)):
            w = float(np.exp(-m * age))
            T_c = c_actions.shape[0]
            for i in range(n):
                idx = (t0 + i) - c_t0
                if 0 <= idx < T_c:
                    result[i] += w * c_actions[idx, :6]
                    weight_sum[i] += w
        weight_sum = np.maximum(weight_sum, 1e-8)
        result /= weight_sum[:, None]
        return result

    def _warmup(self) -> None:
        dummy = {
            "agentview_image": np.zeros((128, 128, 3), dtype=np.uint8),
            "robot0_eye_in_hand_image": np.zeros((128, 128, 3), dtype=np.uint8),
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.zeros(2),
        }
        self.instruction = "warmup"
        self.get_action(dummy)
        self.reset()

    @staticmethod
    def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
        w = float(np.clip(quat[3], -1.0, 1.0))
        den = np.sqrt(max(1.0 - w * w, 0.0))
        if den < 1e-10:
            return np.zeros(3, dtype=np.float32)
        return (quat[:3] / den) * (2.0 * np.arccos(w))

    def _image(self, img: np.ndarray):
        torch = self._torch
        arr = img[::-1, ::-1] if self.ROTATE_180 else img
        arr = np.ascontiguousarray(arr)
        t = torch.from_numpy(arr).permute(2, 0, 1).float()
        return t / 255.0

    def _make_batch(self, obs: dict[str, np.ndarray]) -> dict:
        torch = self._torch
        state = np.concatenate(
            [
                np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
                self._quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64)),
                np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
            ]
        ).astype(np.float32)
        # observation.images.empty_camera_0 は意図的に含めない。
        # modeling_pi05.PI05Policy._preprocess_images は config.image_features のうち
        # batch に無いキーを missing_img_keys として検出し、-1 埋め画像 + mask=False で
        # 自動的に補う実装になっている（学習時と同じ「本物のカメラが無い」ことの表現）。
        # 画像キー名は checkpoint により異なる（配布 pi05_libero: image/image2、
        # lerobot/libero_plus で追加学習した場合: front/wrist）ため、config の
        # image_features を宣言順に読み [正面, 手首] の順で割り当てる。
        batch = {
            "observation.state": torch.from_numpy(state),
            "task": self.instruction,
        }
        cams = [self._image(obs["agentview_image"]), self._image(obs["robot0_eye_in_hand_image"])]
        keys = [k for k in self.image_keys if "empty_camera" not in k]
        for key, img in zip(keys, cams):
            batch[key] = img
        return batch

    def _generate_chunk(self, obs: dict[str, np.ndarray]) -> None:
        """チャンクを1回生成して実行バッファへ積む。"""
        torch = self._torch
        with torch.inference_mode():
            batch = self.pre(self._make_batch(obs))

            # WarmPrior: 出発ノイズ = w×直近action(正規化・max_action_dim へゼロパディング)
            # + sqrt(1-w^2)×標準正規。predict_action_chunk は **kwargs 経由で
            # PI05FlowMatching.sample_actions(..., noise=...) にそのまま渡る
            # （ActionSelectKwargs の TypedDict は実行時には強制されない）。
            noise = None
            if self.NOISE_PRIOR_W > 0 and self._last_chunk_tail_norm is not None:
                cs = self.policy.config.chunk_size
                mad = self.policy.config.max_action_dim
                dev = self._last_chunk_tail_norm.device
                prior = torch.zeros(1, cs, mad, device=dev)
                prior[0, :, : self._last_chunk_tail_norm.shape[-1]] = self._last_chunk_tail_norm
                w = self.NOISE_PRIOR_W
                noise = w * prior + float(np.sqrt(1.0 - w * w)) * torch.randn(1, cs, mad, device=dev)

            chunk = self.policy.predict_action_chunk(batch, noise=noise)  # (1, chunk_size, 7) 正規化空間
            self._last_chunk_tail_norm = chunk[0, -1].clone()  # (7,)
            n = max(1, min(self.EXEC_N, chunk.shape[1]))

            ensembling = self.TEMPORAL_ENSEMBLE_M > 0
            # アンサンブルする場合は履歴に積むため全 chunk_size 分デコードする。
            # しない場合は従来通り実行に使う n 個だけデコードする（挙動・コスト不変）。
            n_decode = chunk.shape[1] if ensembling else n
            actions_full = np.stack(
                [
                    self.post(chunk[:, i]).squeeze(0).float().cpu().numpy().astype(np.float32)
                    for i in range(n_decode)
                ]
            )  # (n_decode, 7) 正規化前の実 action

        t0 = self._step
        if ensembling:
            self._chunk_history.append((t0, actions_full))
            if len(self._chunk_history) > self._ensemble_maxlen:
                self._chunk_history = self._chunk_history[-self._ensemble_maxlen:]
            segment01_5 = self._ensemble_segment(t0, n)  # (n, 6) アンサンブル後
        else:
            segment01_5 = actions_full[:n, :6].astype(np.float64)

        if self.SAVGOL_W:
            ctx = self._savgol_ctx  # (C, 6) 直前実行末尾の文脈
            arr = np.concatenate([ctx, segment01_5], axis=0)
            smoothed = np.stack([self._savgol_filter_1d(arr[:, d]) for d in range(6)], axis=1)
            smoothed_segment = smoothed[-n:]
            half = self.SAVGOL_W // 2
            self._savgol_ctx = smoothed[-half:] if half > 0 else np.zeros((0, 6), dtype=np.float64)
        else:
            smoothed_segment = segment01_5

        gripper_segment = actions_full[:n, 6:7]
        new_actions = list(
            np.concatenate([smoothed_segment.astype(np.float32), gripper_segment], axis=1)
        )
        self._buffer.extend(new_actions)

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if not self._buffer:
            self._generate_chunk(obs)
        action = self._buffer.pop(0)

        # NaN/Inf 保護（モデル使用が前提の異常値ガード）
        if not np.all(np.isfinite(action)):
            action = self._last_action.copy()

        # gripper の二値化（学習分布は±1のみ）と全体クリップ
        action = action.copy()
        action[6] = 1.0 if action[6] > 0 else -1.0
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        self._last_action = action.copy()
        self._step += 1
        return action

    def reset(self, instruction: str = "") -> None:
        self.instruction = instruction
        self.policy.reset()
        self._buffer.clear()
        self._last_action = np.zeros(7, dtype=np.float32)
        self._last_chunk_tail_norm = None  # WarmPrior 無効化: 次チャンクは素のノイズから開始
        self._chunk_history.clear()  # 時間アンサンブル履歴クリア
        self._step = 0
        self._savgol_ctx = np.zeros((0, 6), dtype=np.float64)  # Savitzky-Golay 境界文脈クリア
        self._torch.manual_seed(20260814)
