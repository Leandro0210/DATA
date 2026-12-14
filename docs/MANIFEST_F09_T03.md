# F09-T03 patch manifest

Base PR #32 `ad8da67`. Only CMake and status/handoff are replaced. No old engine source changes. Local evidence is synthetic CPU, CUDA pending.

| File | SHA-256 |
|---|---|
| `CMakeLists.txt` | `7219f4a52a566a063bbc70c9ea7006c9ad7e53cde27e2faaa361a7264a3986ea` |
| `docs/F09_T03_CONTINUOUS_BATCHING.md` | `45e8273429c86250e7434c975738ca1e509a6fc012190b147f818232169c090a` |
| `docs/HANDOFF.md` | `9efbdcda24653782ae6f192979fc5c5b2fcdc3757d1ab89f5701ca8318cb9510` |
| `docs/PROJECT_STATUS.md` | `fb163d35153f191dab10b0802ab119a0f6987213505fe32499bd31c6d8a74c56` |
| `docs/evidence/F09_T03_local_checks.json` | `56fa9590df63d7db920b38ed96bd6efc7fe019847d1bd524f1862873ee96269c` |
| `docs/evidence/F09_T03_synthetic_linux.json` | `aa01e1c980aec05ef2ea1b13bcdabcbbee325c606aa497df67c655eeffffb698` |
| `include/data/batch_backend.hpp` | `c706f2cd369051937220dc0d1673bd9d26ee248448e266edd4839f104625e26f` |
| `include/data/continuous_server.hpp` | `c290c535f61ae091d454ba3ff434fb3692b79bb79d6efe36ff8529b559184449` |
| `include/data/cuda_batch.hpp` | `2fe1df446532e306baf8c19c9ae3e6c8bce8f1cbc3f2a8de93bce7152e31e5fb` |
| `notebooks/17_continuous_batching.ipynb` | `d03dbe044568499223407d15c967dfec7d5e8f0d5e627badf2ca4d6a0890ef97` |
| `scripts/package_continuous_colab.py` | `239124ab094d5a9252daad2a75c8401528e282850e314cb870ae3b472fa8c7e4` |
| `scripts/run_continuous_colab.py` | `4d5239719f2cf4491b7f1a18853e8dbfca216120a5c08da4d17c0dbdd1f77a80` |
| `scripts/verify_continuous.py` | `f6e51d24e64f0c2dd70839c91c42e59492c214fd3dc2d3d7997c9a93dcac598d` |
| `src/inference/batch_diagnostic.cpp` | `803ea0a629bb6962344534b5830caea09ae60fbf0f7b33329d2589c0f2417f86` |
| `src/inference/cuda_batch.cu` | `7fb670bee21683589e9be9791b710d968668c7086db517cb552211c375f62fd3` |
| `src/server/batch_backend.cpp` | `a7be4d5c4f60f0504cb905eba72d3f4d4a7533232f007efd78d4d10ec9626fc9` |
| `src/server/continuous_probe.cpp` | `c7de9248dcb38c0dcd6668d7012fb4a41b65e6e18209ab8f574f8d6bcaef4954` |
| `src/server/continuous_server.cpp` | `03204f143ebaa43690c7dc1d0ff71be094b6547da3bd9895c3009cb44cdd9377` |
| `tests/unit/test_continuous_reference.py` | `a2987c1c33164c092a38688573626188f8ef21815ae519bf4ee8b78e379c1221` |
| `tests/unit/test_continuous_server.cpp` | `4addf2d26eed60e4c917864f02b05fb4b3410a473fa7b7dd10cc5c6c4c966815` |
| `docs/F09_T03_PACKAGING_FIX.md` | `7866a486715b78d59df62442a0a2bc5f2baeb1b3b65ff0427a420da1c34e6a89` |
