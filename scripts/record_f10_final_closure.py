"""Append final status to historical docs without replacing their previous content."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HEADER='## F10-T04B — Final experimental acceptance'
BODY='''

## F10-T04B — Final experimental acceptance

PR #40 merged at `3cc921e`; Windows 4/4 focused tests, strict 344-member bundle. Colab T4: 24 CTest and 4 Python tests passed, four experimental stages PASS, 168/168 evidence hashes. BPE 256/512 formal and 768 prior, encoding 71 documents with exact DATA IDs and roundtrip, serving B1/B4/B16/B64 (364 measured width-64 steps), CUDA event/host-ready QKV/FC1/FC2. Offline audit recomputes raw distributions and verifies archive/response consistency. No repeated model training or prior scoreboard retiming. See `docs/VALIDATION_F10_T04B_FINAL.md`, `docs/REQUIREMENTS.md`, `docs/SCOREBOARD.md` and `docs/results/f10_t04_final/`. The original F10-T04A outputs and pre-run bundle inputs stay frozen. Torch Compiled unavailable; non-universal PCIe and TTFT scope and other partial coverage remain explicit. F10 experimental milestone accepted subject to local strict verification and merge; next F11 final deliverables (notebook, README, report, demo and presentation). Historical pending notes above refer to their original date.
'''
for n in ('docs/PROJECT_STATUS.md','docs/HANDOFF.md','docs/EXPERIMENT_LOG.md','docs/F10_T04_EXPERIMENTAL_CONSOLIDATION.md'):
    p=ROOT/n;raw=p.read_bytes();text=raw.decode('utf-8')
    if HEADER not in text:
        nl='\r\n' if b'\r\n' in raw else '\n';p.write_bytes(raw.rstrip(b'\r\n')+BODY.replace('\n',nl).encode('utf-8'))
    print('PASS status:',n)
