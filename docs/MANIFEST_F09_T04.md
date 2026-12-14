# F09-T04 implementation patch manifest

Base PR #33 `daaf2b9`. Replaces CMakeLists and two status documents only; all other files new. Local CPU synthetic smoke only; Windows and T4 pending.

| File | SHA-256 |
|---|---|
| `CMakeLists.txt` | `3dc82eff3150846bb623d2c817cfce4718f23bf46088e86d4c7947f491f9b483` |
| `docs/PROJECT_STATUS.md` | `a8a4810e3286299183afe3ee18c3ab5a855f629d88d6b2ac173f27a278d5fc83` |
| `docs/HANDOFF.md` | `44acb407d584cd8a37064bbd0a27924e8c1117fa56b05887d3bc7abe151de379` |
| `docs/F09_T04_CONCURRENT_BENCHMARKS.md` | `c162faaa90848487bae6b6479e3b2637a8984770f23eaface56b3c7452eecfa7` |
| `docs/evidence/F09_T04_local_checks.json` | `26a7c24c6731c5e5826fb3c742172b33ead1aaaf69dfd332ab949767bc3b43cd` |
| `docs/evidence/F09_T04_synthetic_linux.json` | `01269d611949a83ba1ee64c0b74d79589f87ba3266704a43f6d6800dad967b81` |
| `src/server/concurrent_benchmark.cpp` | `ed94f6a30eb1628fdc76237cb717c797d31cdc20063766bb6e2ce47f6497b7ee` |
| `scripts/benchmark_concurrent.py` | `927ef8272385274694a3dca9111a6c58441950fe605ecbce68f2f4091f6700fc` |
| `scripts/package_concurrent_colab.py` | `6629055bd6b0b8409810260b920f9a3b436a5e29e30c6cb9a104215d27a7ac43` |
| `scripts/run_concurrent_colab.py` | `91fdb77a7e7d580ac45920d6adc3d84c7b5f91dd63d64f778026a89d70a5718f` |
| `tests/unit/test_concurrent_benchmark.py` | `7ddb4f21f083d8381ddd6915e1dcd7862a29e7cd8405679106f2bb7dbc8d6fce` |
| `notebooks/18_concurrent_benchmarks.ipynb` | `8c1fe502dc19a4d2eae1fd58ad994af84663b404df5a4a271ebb1a8056cd1ab8` |
