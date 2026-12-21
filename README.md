# tigr_transformer

## Package install

```sh
daomai install tigr_tensor-0.1.0 tigr_compute-0.1.0 tigr_sha256-0.4.0 tigr_modelio-0.1.0 tigr_transformer-0.1.0
```

Use DaoMai 0.2.36 for the verified source and native x64 smoke checks. Set
DAOMAI_GITHUB_AUTH to a GitHub Authorization header for the private packages.

Tigr module for one Llama-style decoder with CPU scalar FP32/FP64 logits, grouped-query attention, RoPE, RMSNorm and a gated MLP. Imports use `transformer`.

## Source consumer

```python
from transformer import ModelConfig, make_config

config: ModelConfig = make_config(2, 8, 2, 1, 4, 12, 16, 8, 10000.0, 0.00001)
print(config.dims.max_context)
```

Save as `main.tg` and use `daomai run --strict --path <transformer-root> --path <tensor-root> --path <compute-root> --path <modelio-root> --path <modelio-root>/module main.tg`. Pass the installed DaoMai directory with `--path` when the runtime is absent from the default search. Local source pins for the runtime imports are `tigr_tensor@01f3e3e`, `tigr_compute@b13ec6f` and `tigr_modelio@851aec6`. The I01/I02 roadmap gates also use `tigr_nn@7f6cb5b` and `tigr_tokenizer@862936c`; tensor gradients and token selection here take parameters and token IDs directly.

## APIs and ownership

- `load_model` opens a decoder from a validated config, manifest and Safetensors byte list. Close the returned model to release weights. For external manifests and weights, use modelio's verified manifest and native bounded file adapters before loading.
- `TransformerModel.forward` returns caller-owned `[tokens, vocabulary]` logits.
- `TransformerModel.open_cache` reserves a per-model stream with `capacity` positions, capped at 64 MiB of K/V backing data. `prefill` appends a chunk and `decode` appends one token. Both return caller-owned logits. Projected K/V rows persist across calls and attention includes only the causal prefix. A cache is bound to the loaded model instance. Use a distinct cache for each stream and serialize calls per stream. `close` or `cancel` releases it between synchronous calls. Close caches before closing their model.
- `greedy_token` chooses the last row's maximal logit, with ties resolved by lowest token ID. `sample_token` chooses from that row at the supplied positive temperature and caller-provided uniform draw in `[0, 1)`. Seed the caller's random source for repeatable output.
- `decoder_vjp` differentiates the entire uncached decoder with f64 intermediates and supports up to eight tokens, 4,096 weights and 250,000 scalar tape nodes. It returns logits and the contiguous cotangents of all weights, with offsets in model slot order and a final sentinel. This is the derivative of the continuous reference operations, with both input weights and upstream derivative supplied by the caller. It is unsuitable for validating rounded gradient behavior or training large models.

Rejected invalid tokens, exhausted context, cancelled caches and cache/model mismatches preserve the position. Runtime faults during forward kernels can leave temporary tensors allocated. Cancel the cache after such a fault. Model and cache liveness still require explicit cleanup.

## Local checks

From this repository root, using sibling module checkouts and DaoMai 0.2.36:

```powershell
$runtime = Split-Path (Get-Command daomai).Source
$paths = @('--path', '.', '--path', $runtime, '--path', '../tigr_tensor', '--path', '../tigr_compute', '--path', '../tigr_modelio', '--path', '../tigr_modelio/module')
daomai run --strict --no-cache @paths tests/test_transformer.tg
New-Item -ItemType Directory -Force work | Out-Null
daomai build tests/test_transformer.tg --strict --no-cache @paths --target windows-x64 -o work/test-win.exe
./work/test-win.exe
daomai build tests/test_transformer.tg --strict --no-cache @paths --target linux-x64 -o work/test-linux
```

Run `work/test-linux` from the repository root on Linux. Fixtures include independently generated decoder logits, scalar op examples, real cached vs full parity, greedy/seeded-draw selection, bounded cache and cancel, and finite differences across every weight slot. The `.NET` reference fixture generator is used for tests only.

License: MIT or Apache-2.0.
