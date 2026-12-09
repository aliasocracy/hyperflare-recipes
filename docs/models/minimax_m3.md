# MiniMax M3.1 Flash (`minimax_m3`)

- **Checkpoint and topology:** `minimax-m3-1-flash` ->
  `MiniMaxAI/MiniMax-M3.1-Flash@ce7f4df8` (235.1 GiB stored / device, TP4 on
  SM120/SM121, 1,048,576-token context, 128-token pages,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`).
- **Precision and features:** MXFP8 projections, NVFP4 routed experts, FP8
  target/indexer/DSpark caches. DSpark defaults to 5 drafts (max 7), concurrency
  32, 128-row packed target cap, 64-graph budget, and GPU causal prefix
  allocation. Vision includes temporal patch duplication and spatial patch
  merging (`--language-model-only` omits vision). Retains prepared forwards for
  diagnostic `ignition debug-serve --direct --eager`.
- **Template:** Applies
  `hyperflare_recipes/recipes/minimax_m3/assets/chat_template.patch.json`,
  preserving upstream adaptive thinking and XML tool syntax.
- **Flags:** `--expert-scale-compression csf` (shares expansion scratch across
  routed layers; planning keeps native weight budget), `--no-stream-overlap`,
  `--native-dense-activations`.
