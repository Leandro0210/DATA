# F04-T04 — Validation

Windows Release CTest 9/9 (7.16 s), Python 41/41 (4.439 s); Linux Release CTest 8/8 (course emulation omitted), Python 41/41 and synthetic UBSan PASS. Both: 14 prefill + 35 decode vectors, 50176 logits; exact equality to stateless CPU in reported comparisons; 16 greedy sequences and 371 tokens exactly match frozen PyTorch references. Max abs PyTorch Windows 9.538745116444147e-6, Linux 1.3395129395021854e-5; tolerance atol=1e-3, rtol=1e-4. 19 source hashes and 11 artifact hashes match. Windows end-to-end BPE encode, C++ cached greedy, BPE decode: 8 input / 50 generated tokens, cache position 57, payload 3164160 bytes; text matches F03 reference. No formal speedup measurement, concurrent requests or CUDA inference yet.

Original Windows JSON retained locally; terminal report captured in validation metadata. The verifier checks source and frozen artifact hashes, reference identities, all greedy IDs, consistency of reported metrics and both original Windows executable hashes (on Windows). Windows raw logits were not provided, so individual numerical errors were not independently recomputed. The captured end-to-end result is from the user terminal, not an independent rerun on Windows.

PR #16 pending; F04 technically complete. F05: persistent worker pool, parallel mathematical operators and cached inference, correctness and scaling measurements.
