# Changelog

All notable changes to SystemOne (formerly VonSwift) are documented here. The project follows
[Semantic Versioning](https://semver.org/) and
[Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

## [0.4.0] - 2026-12-09

### Added

- `RequestRejection`: an error that blames the request and carries a
  `rejectionReason` safe to show the caller. `SystemOneEngineError` (invalid
  questions, unsupported media, empty or duplicate criteria, keys and ids),
  `JEVError.promptTooLong` and `.tooManyOptions`, and `D1PromptError`
  conform.
- JEV: `JEVArtifacts.files` pins the files beside the weights by size and
  SHA-256, checked before anything is parsed (`JEVError.pinnedFile`).
  `JEVArtifacts.jev9B` now pins every file the backend reads. It adds
  `config.json`, the shard index, `adapter_config.json`, `judge_config.json`,
  `calibration.json`, `tokenizer.json` and `tokenizer_config.json` to the
  shards, the adapter and the head.

### Changed

- HTTP: `POST /v1/systemone` answers a handler error that is a
  `RequestRejection` with 422 and its reason as `detail` (at most 1,024
  characters), where it used to answer 500. A question the served model
  cannot read, such as a JEV score without six levels, now tells the client
  why. Every other handler error is still a bare 500.
- **Breaking:** `JEVPrompt.render` is now `throws`. More than 16 choice
  options throw `JEVError.tooManyOptions`, where 0.3.x trapped on the label
  index.
- **Breaking:** `JEVError` has two new cases, `tooManyOptions` and
  `pinnedFile`, so an exhaustive `switch` over it needs them.
- JEV: `JEVConfiguration` rejects a `judge_config.json` with a non-null
  `softcap`, a `weights_mode` other than `unmerged`, or `slots.verbalizers`
  that do not match the prompt's labels in slot order. 0.3.x ignored all
  three. autotrust/JEV-9B's own config passes.
- JEV: with the default `artifacts: .jev9B`, a folder whose configs or
  tokenizer differ from the pinned snapshot no longer loads
  (`JEVError.pinnedFile`). Pass `artifacts: nil` for a re-exported or
  fine-tuned folder.

### Fixed

- JEV: an over-long state is cut between characters. A token slice that
  ends inside a multi-byte character decodes to U+FFFD, which 0.3.x left in
  the prompt.
- CPU runs no longer send layer norms to the GPU. MLX 0.31's CPU layer norm
  runs one of its multiplies on the GPU (ml-explore/mlx#4659), so every layer
  norm on a CPU device committed a Metal command buffer, and a busy GPU could
  abort a CPU run with a Metal timeout. Every layer norm now goes through
  `MLXWorkarounds.layerNorm`, which does the same arithmetic on the CPU alone.
  CPU results are bit-for-bit the same and the GPU path is unchanged. The
  stand-in goes away once the pin reaches mlx-swift 0.33.0.

## [0.3.1] - 2026-12-01

### Fixed

- d1-omni float16 on the CPU under macOS 27: every option after a batch's
  first lost the scorer's bias, because Accelerate's BNNS (MLX's float16 CPU
  matmul) adds the bias of a one-column product to its first row only. The
  decision head now adds that bias after a plain matmul. float32 and the GPU
  were never affected.

## [0.3.0] - 2026-11-16

### Added

- JEV: `JEVBackend` (`--backend jev`) serves autotrust/JEV-9B, an open
  Apache-2.0 student of TypeSafe's closed Jev 1.13, on `Qwen35Trunk`.
  - One `bare-v1` prompt per question. A 24-slot float32 head reads the last
    token, with one `calibration.json` temperature per kind.
  - A noul's `true`/`false` meanings and a score's six level meanings are
    folded into the `[question]` line as a `(label: meaning; …)` legend.
  - Choices take 1–16 options and scores exactly six levels. Prompts over
    `maxLength` keep the head 60 % and tail 40 % of the state, as JEV's server
    does.
  - `JEVArtifacts.jev9B` pins the five shards, the adapter and the head.
  - On a tiny transformers + peft reference it matches within 1.1e-5
    relative at float32 (`tools/jev_golden_capture.py`).
  - On the real JEV-9B weights in bfloat16, decision probabilities stay
    within 0.0055 of the float32 reference (`testdata/jev_golden_v1.json`).
    Tokenizer ids and prompts match exactly.
- `LoRAAdapter`: a peft LoRA merged into `Qwen35Trunk`'s linear layers as they
  load, exactly as `merge_and_unload` does onto the stored base. Plain LoRA
  only, and every adapter tensor must be used.
- `Qwen35Trunk(store:configuration:dataType:adapter:loadsReadout:)`:
  `loadsReadout: false` skips an untied language-model head that a model
  never reads.
- `ReversibleDecoderTokenizer` (`HubDecoderTokenizer.decode`).

### Changed

- `swift-transformers` is required as 1.1.6 up to the next minor version instead
  of exactly 1.1.6, matching WhisperKit, so an app using both resolves one
  version. `Package.resolved` moves to 1.1.9, where the tokenizer parity tests
  pass unchanged.

## [0.2.0] - 2026-11-12

### Added

- Video: `SystemOneMedia.video(VideoClip)` (decoded frames and their fps),
  read by d1-2B and d1-Omni-2B through LFM3-VL's video processor.
  - Frames are sampled at 2 a second and resized to one size inside the
    clip's pixel budget. Each pair of frames runs through the tower as one
    temporal patch.
  - `<|video|>` expands to each pair's `<t seconds>` and tokens, with
    d1-Omni-2B's and d1-2B's own timestamp arithmetic.
  - Other backends refuse video.
- No state: `SystemOneState.media` (d1's `state=None`) makes the request's
  media the whole state, so a d1-Omni-2B spoken state is a clip alone.
  - d1-2B, d1-Omni-2B and d1-3B prompts write no state block and no
    `QUESTION:` line; set rows open further questions with nothing.
  - d1-omni-600M reads it as an empty state (`{}` with audio, as trained),
    and text-only backends as an empty state.
  - Its `Codable` form is `"state": null`. The HTTP server still reads a
    `null` state as the text `None`, as the Python von server does.
  - Exhaustive `switch`es over `SystemOneState` need the new case.
- d1-Omni-2B spoken questions: `QuestionEntry.spoken` attaches a clip that
  takes the place of a question's instructions.
  - `D1SetBackend` writes the clip's `<|audio|>` markup where the
    instructions would be and fills it with the clip's features, as d1's
    `media.py` places a spoken question.
  - `DecisionBackend.hearsSpokenQuestions` (default `false`) lets
    `SystemOneEngine` refuse spoken questions for backends that cannot hear
    them. Encoding a request with a spoken question throws, since the wire
    format carries no audio.
  - `DecoderFeatures` fills several placeholder tokens per row (`tokens:` and
    a dictionary per row), so a picture state and spoken questions share one
    row.
- d1-Omni-2B audio: `D1SetBackend` takes `SystemOneMedia.audio` when the
  checkpoint has an `audio_encoder_config`.
  - Clips are resampled to 16 kHz as d1's `media.py` does (new
    `SincResample`) and written as `<|vision_start|><|audio|>…<|vision_end|>`
    before the state.
  - They are encoded once by the new `LFM3AudioEncoder` (LFM3-Omni's log-mel
    front end, convolutional downsampler, sliding-window LFM2 stack, and
    projector), and their features fill every set row's `<|audio|>` tokens.
  - `LFM2Trunk` loads a stack without token embeddings under any prefix and
    runs it over feature vectors with an optional sliding window.
  - `DecoderFeatures` takes a placeholder token per row, so pictures, clips
    and text share a forward.
- d1-2B pictures: `D1SetBackend` takes `SystemOneMedia.images`.
  - Pictures are capped at `d1_vision_max_pixels` with Pillow's bicubic filter
    and written as `<|vision_start|><|image|>…<|vision_end|>` before the state.
  - They are encoded once by the new `LFM3VLVision` (LFM3-VL's processor,
    gated-convolution and axial-RoPE tower, and projector), and their features
    fill every set row's `<|image|>` tokens. `LFM3Trunk` takes
    `DecoderFeatures`.
- d1-3B pictures: `D1ChatBackend` takes `SystemOneMedia.images`.
  - Pictures are capped at one megapixel with Pillow's bicubic filter and
    written as LFM2-VL's `<image>` markup before the state.
  - They are encoded by the new `LFM2VLVision` (SigLIP2 NaFlex tower, tiling,
    and projector, as transformers' LFM2-VL), and their features fill the
    `<image>` tokens through `DecoderFeatures`.
  - Several questions on one picture still share one prefilled state.
- `AntialiasedResize` adds the cubic filter and Pillow's kernel next to
  torchvision's, both reproduced bit for bit.
- Wire schema, closer to TypeSafe's:
  - `instructions` is optional; a noul without it needs criteria.
  - Choice and noul criterion values may be objects or arrays, which reach
    the model as `json.dumps` text.
  - The per-question option cap comes from the served model's
    `ModelProfile.maximumOptionsPerQuestion`: 64 for von and d1-omni, 255 for
    `DecisionModelProfile`. `WireSafetyLimits` now defaults to 255.
  - Every profile's `GET /v1/models` carries TypeSafe's `models` list next to
    OpenAI's `data`.
  - A request with a `Content-Encoding` other than identity gets
    `415 Unsupported Media Type`.
- `DecisionModelProfile` for backends that render their own prompts, and
  `system-one serve --backend d1-3b|d1-2b|d3|decisiontune|marker|tree` to serve
  them.
- Weight formats for the next model families: safetensors float16, bfloat16,
  and integer tensors (`SafetensorsDataType`); sharded checkpoints
  (`SafetensorsCheckpoint`, over a shared `TensorStore` protocol); and MLX
  affine-quantized weights at 2–8 bits, loaded as `QuantizedLinear` or a
  packed quantized embedding, with group size and bits read from the stored
  shapes and checked against `config.json` (`MLXQuantizationConfiguration`).
  A pure-Swift `AffineQuantization` reference and
  `testdata/mlx_affine_quantization_v1.json` (`tools/mlx_quantization_fixture.py`,
  mlx 0.32.4) pin MLX's packing.
- CI runs MLX checks from the Xcode test bundle (`SYSTEMONE_MLX_TESTS=1`) on
  tiny fixtures.
- `SystemOneD1` loads LiquidAI's mlx-vlm exports (`d1-omni-600M-MLX-fp16`,
  `-MLX-8bit`) as well as the PyTorch checkpoint: `D1WeightLayout`, an
  export schema matching the published tensor names, and quantized linears and
  token embedding. `D1Weights.init(modelFolder:configuration:artifact:precision:)`
  opens either; `D1Backend` uses it.
- `SystemOneEncoders` (Apache-2.0): `ModernBERTEncoder`, a config-driven
  ModernBERT / mmBERT / Ettin encoder, and `EncoderAttention` for padded rows,
  explicit position ids, and per-row visibility (tree layouts with the sliding
  window on position ids). Checked against transformers' `ModernBertModel` with
  `testdata/modernbert_tiny/` (`tools/modernbert_fixture.py`). See
  [docs/ENCODERS.md](docs/ENCODERS.md).
- Encoder decision backends in `SystemOneEncoders`: `DecisionTuneBackend`
  (DecisionTune 1.0), `MarkerHeadBackend` (Laya and Julia-1), and
  `TreeDeciderBackend` (tasksource-decider-nano, with its tree attention). The
  prompts match each reference's packed ids, and the heads match the reference
  heads on a tiny encoder (`testdata/encoder_decisions/`,
  `tools/encoder_decisions_fixture.py`).
- `SystemOneDecoders` (Apache-2.0): `Qwen35Trunk`, the Qwen3.5 text trunk
  (Gated DeltaNet and gated full attention) returning final-norm hidden states
  for decision readouts. It loads transformers checkpoints and mlx-lm exports,
  dense or quantized, under any published prefix. `DecoderAttention` gives
  causal, bidirectional (d3-style), or per-row visibility plans with explicit
  positions; `DecoderCache` holds a one-row prefix that many rows can read; and
  `readoutRows(_:)` gathers output-embedding rows without full-vocabulary
  logits. The gated delta rule runs in chunks as transformers does. Checked
  against transformers and mlx-lm with `testdata/qwen35_tiny/`
  (`tools/qwen35_fixture.py`). See [docs/DECODERS.md](docs/DECODERS.md).
- `D3Backend`: the d3 family (vllm-sr d3, -lite, -mini, -flash, -edge) on the
  Qwen3.5 trunk, with the reference's prompt (`QwenChat` ChatML, thinking off),
  `noncausal_full_attention`, the 255-way answer-code readout, and its choice,
  noul, and score answers. `HubDecoderTokenizer` reads the folder's tokenizer.
  Prompt goldens and tiny-readout answers in `testdata/d3_tiny/`
  (`tools/d3_fixture.py`).
- `LFM2Trunk` (`SystemOneDecoders`): the causal LFM2 / LFM2.5 trunk (gated
  short convolutions and GQA) with the shared plans, prefix caches, and
  readout rows. Checked against
  transformers with `testdata/lfm2_tiny/` (`tools/lfm2_fixture.py`).
- `D1ChatBackend` (`SystemOneD1`): d1-3B's text decisions, with the
  reference's prompt, single-token option codes, max-pooled next-token
  readout, and answers; a request's questions share one prefilled state.
  Goldens in `testdata/d1_3b_tiny/` (`tools/d1_3b_fixture.py`).
- `LFM3Trunk` (`SystemOneDecoders`): d1-2B's LFM3 backbone (7-tap gated
  convolutions, gated GQA with LFM3's partial RoPE, sliding attention, and
  sandwich norms), checked against mlx-vlm with `testdata/lfm3_tiny/`
  (`tools/lfm3_fixture.py`).
- `D1SetBackend` (`SystemOneD1`): d1-2B's noul, choice, and score answers
  under set attention, with escaped caller text, `d1_codes` option codes,
  calibrated temperatures, and median score levels. Rows and answers are
  checked against mlx-vlm's `d1_lfm3_vl` with `testdata/d1_2b_tiny/`
  (`tools/d1_2b_fixture.py`).
- `SystemOneD1`: LiquidAI d1-omni-600M (text, images, and speech) as a
  `DecisionBackend`, verified against the pinned snapshot's own code with
  `tools/d1_golden_capture.py` and `testdata/d1_golden_v1.json`. Image and
  audio requests run the media prefix through the trunk once and reuse its
  keys, values, and conv state for every question (a three-question photo on
  an iPhone 14 Pro: 5.0 s to 2.9 s).
- `DecisionBackend`, `PlannedRow`, and `DecisionPlan`: the extension point for
  System One models; `SystemOneEngine.d1(modelFolder:)` and
  `SystemOneEngine.von(tokenizerFolder:verifiedWeightsURL:)` factories.
- `D1Precision`: an opt-in float16 mode for d1 (`precision:` on
  `SystemOneEngine.d1`, `D1Backend`, and `D1Weights`) that halves weight
  memory (2.24 GB to 1.12 GB in MLX) so d1-omni-600M runs on 4 GB iOS
  devices (verified on an iPhone 13: 1.78 GB MLX peak, 1.07 GB to spare). Weights convert to float16 on the CPU at load,
  and a weight beyond float16's range fails the load instead of becoming
  infinity; the mel front end, logits, and calibration stay float32.
  The iOS harness picks float16 when `os_proc_available_memory()` is too small
  for float32 and shows the loaded precision.
- d1 head-only training spike (internal): `D1HeadTraining` computes a masked
  cross-entropy over the decision head's raw logits, with the trunk frozen and
  every head weight passed to `valueAndGrad`. `tools/d1_training_capture.py`
  records PyTorch's loss, gradients, and one gradient-descent step in
  `testdata/d1_training_golden_v1.json`; on the GPU, Swift matches all 31
  head gradients to 3e-5 relative in norm, and the step's loss (3.8168 to
  3.4239) to 2e-5. See `docs/FEDERATED.md`.
- `SystemOneMedia`, `RGBImage` (including `init?(cgImage:)`), and `AudioClip`.
- `ModelProfile`, `VonModelProfile`, and `D1ModelProfile` for model-agnostic
  HTTP admission and service metadata.
- Shared `WeightSpecification`, `PinnedArtifact`, and `WeightsError`; I64
  safetensors tensors; torch-exact `AntialiasedResize` and Slaney
  `MelFilterbank`.
- `system-one serve --model-folder` serves d1.
- The iOS harness runs d1 on device with photo-library, camera, and
  microphone input, plus a `-selfTest` launch mode; verified on an iPhone 14 Pro.
- iOS 17 platform support for the library.
- `Examples/SystemOneHarness` (formerly `VonHarness`), a SwiftUI app that loads the verified weights on an
  iPhone or iPad and reports `systemOne` answers, latency, and memory.
- CI build of the harness for generic iOS devices.
- `SystemOneChat`, a chatbot whose control flow is a System One model.
  - Each step asks one `choice` question about the user's message, with every
    tool an option and `generate_text` last as the catch-all.
  - Replies come from a `TextGenerator`: Apple Intelligence through
    FoundationModels on macOS and iOS 26 or later.
  - `maxActionsPerTurn` defaults to 1, because d1 cannot tell when a turn is
    finished.
  - `HTTPDecider` asks a `system-one serve` endpoint instead of a local model,
    for the iOS Simulator, where MLX cannot run.
- `system-one-chat`, a command-line chat over a local d1 folder.
- `Examples/SystemOneChatApp`, a SwiftUI chat app for iPhone, iPad, and Mac.

### Changed

- Safetensors headers with `"__metadata__": null`, which `mx.save_safetensors`
  writes when given no metadata, now load with no metadata, as the reference
  implementation reads them. Other non-object metadata is still rejected.
- **Breaking:** `D1Weights.safetensors` is now `store` (`any TensorStore`), and
  `D1Weights.init(safetensors:configuration:precision:)` is
  `init(store:configuration:precision:quantization:)`.

- **Breaking:** the package is now `SystemOne`. Modules: `SystemOne` (core),
  `SystemOneVon`, `SystemOneD1`, `SystemOneHTTP`; the executable is
  `system-one`. `VonEngine` → `SystemOneEngine`, `VonState` →
  `SystemOneState`, `VonStateField` → `StateField`, `VonBatchingStrategy` →
  `BatchingStrategy`, `VonEngineError` → `SystemOneEngineError`,
  `VonHTTPServer` → `SystemOneHTTPServer`, `VonWireCodec` →
  `SystemOneWireCodec` (now takes a `profile:`), `VonCORSConfiguration` →
  `CORSConfiguration`, `VonWeightsError` → `WeightsError`.
- **Breaking:** `VON_API_KEY` / `VON_CORS_ORIGINS` are now `SYSTEMONE_API_KEY`
  / `SYSTEMONE_CORS_ORIGINS`.
- The engine resolves each question as soon as its rows finish, for every model.

### Licensing

- `SystemOneD1` is a port of d1-omni's reference code and is distributed under
  the LFM Open License v1.0 (`LICENSES/LFM-Open-License-1.0.txt`), which limits
  commercial use by entities with $10M or more in annual revenue. All other
  modules remain Apache-2.0.
- The repository moved to `rchatham/SystemOne.swift`.

## [0.1.0] - 2026-10-20

Initial release. A native Swift + MLX implementation of the
[von](https://github.com/wfzyx/von) "System One" decision model, verified
against the Python reference at every stage.

### Added

- Pinned byte-level BPE tokenizer (via `swift-transformers` 1.1.6) with exact
  Python parity, including the 541-token Unicode input.
- Deterministic safetensors conversion of the pinned `option_marker.pt`
  checkpoint into a 1,581,259,300-byte, 178-tensor artifact with whole-file and
  per-tensor SHA-256 verification.
- ModernBERT backbone (embeddings, RoPE, sliding/full attention, gated MLP) on
  Apple Silicon CPU/GPU via `mlx-swift`.
- Decision head (OptionMarker scorer) with input-conditioned temperature
  calibration and float32/double boundary parity.
- Typed public API: `decide`, `judge`, `rate`, and `systemOne` over ordered,
  `Codable & Sendable` state, question, and answer models.
- Security-hardened SwiftNIO HTTP server with `/v1/systemone` parity, bounded
  framing/concurrency/deadlines, Bearer auth, and an explicit CORS allowlist.
- Order-preserving, resource-bounded JSON wire codec (backed by the released
  `rchatham/JSON.swift` 1.1.0).
- Bounded multi-question microbatch fan-out with `.sequential` / `.automatic` /
  `.batched` strategies and a stable `B × L²` memory guard.
- Reproducible Release Xcode and Python MPS benchmark harnesses.
- Model-free Swift and Python test suites plus opt-in CPU/GPU parity tests.
- macOS GitHub Actions CI with a manual production-weight parity job.

### Changed

- The ordered bounded JSON parser is now sourced from the published
  `rchatham/JSON.swift` package rather than a vendored copy.

### Licensing

- Apache-2.0 with attribution in `THIRD_PARTY_NOTICES.md`. Model weights are
  user-generated via `tools/download_model.py` + `tools/convert_option_marker.py`.

[Unreleased]: https://github.com/rchatham/SystemOne.swift/compare/0.4.0...HEAD
[0.4.0]: https://github.com/rchatham/SystemOne.swift/releases/tag/0.4.0
[0.3.1]: https://github.com/rchatham/SystemOne.swift/releases/tag/0.3.1
[0.3.0]: https://github.com/rchatham/SystemOne.swift/releases/tag/0.3.0
[0.2.0]: https://github.com/rchatham/SystemOne.swift/releases/tag/0.2.0
[0.1.0]: https://github.com/rchatham/SystemOne.swift/releases/tag/0.1.0
