### GRPO Multi-modal (Multi-Image/Video) Support Design

This document specifies the design to extend `GRPOTrainer` for per-sample multiple images and video (frame sequences), with Processor supporting both plain-text and message-type prompts.

### Roles and Responsibilities

- Dataset
  - Provide samples with `prompt` (string or messages), optional `images` (List[Image]), optional `videos` (List[Frame]), and optional `media_positions`/`metadata`.
  - Backward compatible with single `image` by normalizing to `images=[image]`.

- Processor
  - Accept both `text=[...]` and `messages=[...]` as input. When `messages` is provided, the processor must accept it and internally apply chat templates or message-to-text conversion.
  - Accept `images=[[...]]` and/or `videos=[[...]]` per-sample lists.
  - Output unified tensors and metadata:
    - `input_ids`, `attention_mask`.
    - `pixel_values` flattened across all visual items in batch.
    - `visual_item_lengths` (length per visual item), `visual_items_per_sample` (count per sample).
    - Optional model-specific: `image_grid_thw`, `pixel_attention_mask`, `image_sizes`.
  - Apply video frame sampling according to training spec (e.g., `max_video_frames`, `video_frame_strategy`).

- GRPOTrainer
  - Insert media tokens in prompts/messages according to `image_insert_policy` and optional `media_positions`.
  - Maintain batch handling for variable-length visual inputs using offsets derived from `visual_item_lengths` and `visual_items_per_sample`.
  - Build inputs for Transformers and vLLM pathways consistently. For vLLM, map to `multi_modal_data` with keys from training spec (`image_key`, `video_key`).
  - Preserve existing reward and loss computation (text-based completions).

### Processor I/O (messages-capable)

Input (batch):
- `text: List[str]` and/or `messages: List[List[Message]]]`
- `images: List[List[Image]]]` (optional)
- `videos: List[List[Frame]]]` (optional)
- Options: `padding_side=left`, `add_special_tokens=false`, `image_insert_policy`, `inline_media_positions_key`.

Output:
- `input_ids: Tensor[int]`, `attention_mask: Tensor[int]`.
- `pixel_values: Tensor` (flattened visual items)
- `visual_item_lengths: List[int]`
- `visual_items_per_sample: List[int]`
- Optional: `image_grid_thw`, `pixel_attention_mask`, `image_sizes`.

### Trainer Utilities

- `build_visual_offsets(visual_item_lengths, visual_items_per_sample)` → cumulative offsets for slicing.
- `_slice_visual_inputs(start, end, meta)` → consistent slicing for `pixel_values` and optional visual tensors.

### Prompt/Message Handling

- If `messages` are provided, keep structure and insert media tokens per policy:
  - `prefix`: prepend N media tokens to the first user message.
  - `inline`: use `media_positions` when available; otherwise fall back to prefix.
- For models expecting a single video token, collapse frames; for others, repeat image tokens per frame.

### vLLM Integration

- Server mode: gather prompts/messages, build `multi_modal_data`:
  - Images → `{image_key: [img1, ...]}`
  - Video → `{video_key: [frame1, ...]}` or `{image_key: [frame1, ...]}` depending on model.
- Colocate mode: same mapping per-rank; handle TP gathering when needed.

### vLLM 経路における懸念点（Risks/Constraints）

- マルチイメージ/動画のフォーマット差異
  - 親実装の vLLM 経路は `image`（単一）前提の箇所があり、`images`（複数）や `videos` はそのままでは伝播されない。
  - 対策: adapter で frames→images へ統一のうえ、vLLM 側 `multi_modal_data` への配列渡しに対応するラッパーを導入する（要追加実装）。暫定策として代表フレーム/上限N枚に削減する運用も可能。

- 重量ペイロードの集約/ブロードキャスト
  - Server モードでは画像/フレームのシリアライズ/配布が大きなオーバーヘッドになる。
  - 対策: URI 参照（ローカル/オブジェクトストレージ）を許容する入出力契約を設け、vLLM サイドで lazy ロード可能にする（将来対応）。

- パラメータ同期とステップ整合
  - 学習中に vLLM 側へ重みを同期するが、GRPO の生成タイミング（steps_per_generation×num_iterations）とずれると旧重みで生成される可能性がある。
  - 対策: 生成タイミングで同期タグ（_last_loaded_step）を厳密化、generate_every と grad accumulation の整合を確認する。

- ログ確率/隠れ状態の計算
  - 生成は vLLM、logprob/entropy は Transformers 側で計算する構造。重みの不一致があると重要度サンプリングの前提が崩れる。
  - 対策: 生成直前の同期、generate_every の調整、KL/IS の分岐を明示（旧 logprob を None にできる条件）。

- モデル実装の差異
  - vLLM の `model_impl` や Vision 対応の可否（Gemma-3 など）に依存。サポート外のマルチモーダルは失敗する。
  - 対策: vLLM バージョンを要件どおりに固定（>=0.10.0）、`image_key`/`video_key` をモデル毎に切替可能に。

- メモリ/バッチ制約
  - `max_num_batched_tokens` や `max_model_len` と画像数が衝突し、OOM になる可能性。
  - 対策: 画像/フレームの上限、バッチトークン上限を設定。TP を用いた水平拡張。

### Specs and Configs

- `specs/data/dataset_specs.yaml`
- `specs/data/preprocessing_specs.yaml`
- `specs/models/training_specs.yaml`
- `specs/schemas/*.json`

### Validation and Limits

- Enforce `max_visual_items` per sample.
- Ensure `sum(visual_item_lengths) == pixel_values.shape[0]`.
- Backward compatibility path: single `image` normalized.

### Testing

- messages vs text processor inputs
- multi-image and video sampling correctness
- slicing correctness in token/hidden-state paths
- vLLM inputs in server/colocate modes


