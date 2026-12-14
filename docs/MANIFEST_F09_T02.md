# F09-T02 patch manifest

Base: `a05bf9d`. Files below are SHA-256 of the LF archive bytes.

- `CMakeLists.txt`: `0949a1366e6087fa5c20a383a27093b50301f7f089a43b72ee2540448ced4e22`
- `docs/HANDOFF.md`: `d3999de13743b485e10c2911027be5010e8d5d44505ea6cf9d0a9c24cc9f4d7e`
- `docs/PROJECT_STATUS.md`: `81aa857789530a8ee21d6d1596277a3b4eb90cac657dbf8c55a6f6518037ddc0`
- `docs/F09_T02_INFERENCE_SERVER.md`: `bd49fccb277aa6f3e100ff3a12caa7f36be73215b5aa5136ea25b6f1c7536717`
- `docs/evidence/F09_T02_local_checks.json`: `12be46383b26c59f6136be2d0b7a827daea7cde93d8168413cb5376568a93dee`
- `docs/evidence/F09_T02_synthetic_linux.json`: `52c9cb8622cd887e36447ccc2a50d1d9ec58ae453eaef22f5691e89a08e8ccc5`
- `include/data/inference_engine.hpp`: `3598d83ea335fed7dd8107da3181680c573785d1a2c26eb159dd0335def8062f`
- `src/server/inference_engine.cpp`: `02fda05eb901fa94b332eff598fb390e4527731bc7b9f59405f1919e03fffa68`
- `src/server/inference_server_probe.cpp`: `e5bfa98d2b56681632cbd63729f131f0fb5018889153a7ab4db81eb6c4f768ed`
- `scripts/verify_inference_server.py`: `82455c47ae2f13c89aea35aa448b39a0db89511fb3e82b19e5470ebc6bb152b6`
- `scripts/package_inference_server_colab.py`: `3a029ad19f39439991df3e91bc12e5977920925d129d1f28a10c6accc986c680`
- `scripts/run_inference_server_colab.py`: `034147bee829814b98d4246adaff087351865a22bd27b43037e734beaa47d7d0`
- `tests/unit/test_inference_server_reference.py`: `f7a74e0a162d958a49d2fab62f82bad18445ac481d60c682c7fa2b8d34bccc1a`
- `notebooks/16_inference_server.ipynb`: `fc4c3efed53e6ee4f72b087959f2d96c6a32bb698bb55b926cb66e9de56bfd14`

Packaging correction: the three updated files above supersede the initial patch versions. See `docs/F09_T02_PACKAGING_FIX.md`.
