# F09-T02 — Colab packaging correction

Initial Windows validation succeeded (14 CTest, 107 Python, 90 successful requests, 380 matched IDs). The first Colab archive had 257 manifest members, `status: failed`, and zero commands. Its manifest omitted `docs/evidence/F08_T03_validation.json`, required by `verify_request_server.prior()`. The previous 242 members were present, but the pin describing them was not. The original runner did not capture a traceback for early preflight failures, so the missing dependency is diagnosed by inspecting the actual manifest and reproducing the verifier failure locally.

The corrected packager includes that pin (258 expected members for this checkout). The runner explicitly checks it and records `failure.txt` plus the failure type and message in status if an exception occurs. The notebook displays subprocess output. No engine, CMake, verifier, or source pin used by the Windows report changes. Preserve the original failed ZIP separately and regenerate the bundle. All original hash checks and GPU validation remain mandatory.

Local regression: actual prior verifier reproduced FileNotFoundError with the missing pin; corrected packager required set includes it; patched runner archived traceback and retained failed status/nonzero exit on a deliberately incomplete test manifest. Python syntax checks passed. This is a packaging test, not a real Colab or CUDA rerun. The real tokenizer and seven course files are unavailable in the local reconstruction.

Original failed evidence SHA-256: `7be67f33326cb95d30ff8805feeb6b576dfed2ef2c403274fe054528f3cbc205`.
