# F06-T02 — Naive CUDA causal multi-head attention

Base: PR #20 merge `0b805a0` (`0c424aa`), verified clean main and strict audit PASS according to the user's terminal. Preserve F06-T01 primitive source and diagnostic evidence; new diagnostic has no CPU attention bridge.

## Design
- `cuda::causal_attention(const Matrix& qkv, size_t heads, size_t window=0)` takes GPU [N,3D] packed Q,K,V; D must divide into heads. Returns [N,D]. `window=0` is full causal; otherwise visible keys start at max(0,q-window+1). Window greater than N is allowed.
- Three kernels: scores (one thread per [head,q,k], invalid scores initialized to zero but excluded); masked stable softmax (one thread per [head,q], subtract row max, normalize visible interval only); values (one thread per output channel/token). All calculations FP32, default stream, 256-thread grid-stride launches, `--fmad=false`. Synchronize before scratch destruction. Finite inputs/intermediates required.
- Dense in-place score/probability scratch H*N*N floats; output N*D floats. For H=4,N=256 scratch 1 MiB; sliding window restricts work but does not reduce scratch reservation. No tiling, fusion, external numerical libraries, persistent GPU KV cache or benchmark yet.
- `data_cuda_attention_probe` executes all 16 first-block diagnostic stages on GPU, downloads only for evidence; final norm/tied projection diagnostic, not full model. No CPU math library linked in this target. Original `data_cuda_ops_probe` unchanged.

## Validation gates (pending real T4)
- 13 synthetic shape/window cases (N=1,3,17,257, heads=3, hd=5, windows 0/1/8; plus N=9,H=4,hd=64,W=8); analytic uniform weights and large logits; repeat exact, causal prefix invariance, four invalid inputs.
- 6 frozen model cases, 96 GPU stages, 100928 values vs PyTorch and separately CPU seq, atol=1e-3 rtol=1e-4, repeated deterministic, 3 model weight roundtrips, 5 rejected CLI inputs. Archive all GPU and CPU activations for independent audit.
- T4 SM75 Release NVCC, expected 16 CTest and 54 Python tests; memcheck/racecheck/initcheck synthetic and trained N=8 memcheck. No performance claims.
- Local CPU-only regression: 10/10 CTest (course emulation header absent), 54/54 Python, strict host syntax PASS. Frozen artifacts and all 15 prior source pins PASS. Harness exercised with CPU stand-in only and raw metric recomputation PASS; this is not GPU validation. NVCC/GPU unavailable locally.

## Reproduction
Windows CPU OFF regression, then `python -X utf8 scripts/package_cuda_attention_colab.py --out "$HOME/Downloads/DATA_F06_T02_ColabBundle.zip"`. Run `notebooks/07_cuda_attention_naive.ipynb` on fresh T4 runtime, upload bundle, return `DATA_F06_T02_ColabEvidence.zip` even if failure. Do not commit until real evidence passes.
