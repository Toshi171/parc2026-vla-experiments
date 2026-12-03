"""予選のLoRAマージ実装。作成当時の『未実行』コメントは古く、
学習state・merged生成物・予選提出ZIPが残る。公開整理版は今回実行していない。
既存出力の上書きを拒否する変更を加えた。詳細は docs/provenance.md。
"""
import gc
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file as load_safetensors
from safetensors import safe_open

from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "model_weights" / "pi05_libero"

# 0.4.4 の PI05Config に存在しない 0.6.0 固有フィールド（実ソース比較で確認済み。
# lerobot を更新した場合は要再確認）。
FIELDS_UNKNOWN_TO_0_4_4 = [
    "action_feature_names",
    "relative_exclude_joints",
    "use_relative_actions",
    "pretrained_revision",  # merge_v2.py と同じ理由（0.4.4 未対応の共通フィールド）
]

run_name = sys.argv[1]
out_root = ROOT / "train" / "outputs" / run_name
ckpts = sorted((out_root / "checkpoints").glob("[0-9]*"))
assert ckpts, f"checkpoint が見つからない: {out_root}/checkpoints"
ckpt = ckpts[-1] / "pretrained_model"
assert (ckpt / "adapter_model.safetensors").is_file(), f"adapter が無い: {ckpt}"
merged_dir = out_root / "merged"

cfg = PreTrainedConfig.from_pretrained(ckpt)
cfg.device = "cpu"
cfg.pretrained_path = str(BASE)
cfg.use_peft = False
cfg.compile_model = False

# --- base_policy: PI05Policy.from_pretrained() を使わず自前ロードする ---
# (理由は本ファイル docstring 参照。v6_pi05/policy_server.py の MyPolicy.__init__
#  と同じロジック)
base_policy = PI05Policy(cfg)

ckpt_file = BASE / "model.safetensors"
state_dict = load_safetensors(str(ckpt_file))
with open(ckpt_file, "rb") as f:
    header_len = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(header_len))
shared_aliases = header.get("__metadata__", {}) or {}
restored = []
for missing_key, source_key in shared_aliases.items():
    if missing_key not in state_dict and source_key in state_dict:
        state_dict[missing_key] = state_dict[source_key]
        restored.append(missing_key)
if restored:
    print(f"safetensors 重み共有デデュープを復元: {restored}")

fixed_state_dict = base_policy._fix_pytorch_state_dict_keys(state_dict, cfg)
remapped_state_dict = {
    (k if k.startswith("model.") else f"model.{k}"): v for k, v in fixed_state_dict.items()
}
missing_keys, unexpected_keys = base_policy.load_state_dict(remapped_state_dict, strict=True)
assert not missing_keys and not unexpected_keys, (
    f"base_policy の state_dict ロードに失敗: missing={missing_keys} unexpected={unexpected_keys}"
)
print("base_policy: model.safetensors 全キーのロードを確認 (missing/unexpected 無し)")

# --- LoRA アダプタをマージ ---
peft_policy = PeftModel.from_pretrained(base_policy, str(ckpt), is_trainable=False, torch_device="cpu")
merged = peft_policy.merge_and_unload(safe_merge=True)

if merged_dir.exists():
    raise FileExistsError(f"Output already exists: {merged_dir}")
merged_dir.mkdir(parents=True)

merged.config.use_peft = False
merged.config.pretrained_path = None
merged.config.push_to_hub = False
merged.config.repo_id = None
merged.config.device = None
merged.config.compile_model = False
merged.save_pretrained(str(merged_dir))

for pattern in [
    "policy_preprocessor.json",
    "policy_preprocessor*.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor*.safetensors",
]:
    for p in ckpt.glob(pattern):
        shutil.copy2(p, merged_dir / p.name)

# LoRA キーが残っていないか確認
with safe_open(merged_dir / "model.safetensors", framework="pt", device="cpu") as w:
    assert not any("lora_" in k.lower() for k in w.keys()), "マージ後に LoRA パラメータが残存"

# 0.4.4 の draccus が未知フィールドを拒否するためサニタイズ
cfg_path = merged_dir / "config.json"
d = json.loads(cfg_path.read_text())
removed = [k for k in FIELDS_UNKNOWN_TO_0_4_4 if d.pop(k, None) is not None]
cfg_path.write_text(json.dumps(d, indent=2))
print(f"sanitized config (removed: {removed})")
print(
    "NOTE: FIELDS_UNKNOWN_TO_0_4_4 は 2026-08-14 時点のソース比較に基づく静的リスト。"
    " lerobot のバージョンを変えた場合は venv_policy/venv_train 双方の"
    " configuration_pi05.py を diff して再確認すること。"
)

del peft_policy, base_policy, merged
gc.collect()
torch.cuda.empty_cache()
print(f"MERGED OK -> {merged_dir}")

# --- 0.4.4 側での往復確認（このスクリプトの続きとして手動実行を推奨） ---
# ./venv_policy/bin/python -c "
#     import json
#     from pathlib import Path
#     from lerobot.configs.policies import PreTrainedConfig
#     from lerobot.policies.pi05.modeling_pi05 import PI05Policy
#     from safetensors.torch import load_file
#     ckpt = Path('train/outputs/<run_name>/merged')
#     cfg = PreTrainedConfig.from_pretrained(str(ckpt)); cfg.device = 'cpu'; cfg.compile_model = False
#     policy = PI05Policy(cfg)
#     sd = load_file(str(ckpt / 'model.safetensors'))
#     fixed = policy._fix_pytorch_state_dict_keys(sd, cfg)
#     remapped = {(k if k.startswith('model.') else f'model.{k}'): v for k, v in fixed.items()}
#     missing, unexpected = policy.load_state_dict(remapped, strict=True)
#     assert not missing and not unexpected, (missing, unexpected)
#     print('0.4.4 roundtrip OK')
# "
