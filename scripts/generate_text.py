"""UTF-8 terminal convenience wrapper for the C++ generator (no inference in Python)."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-dir',type=Path,default=ROOT/'build');p.add_argument('--weights',type=Path,default=ROOT/'artifacts/inference/f03_base_v1/trained/weights.bin');p.add_argument('--merges',type=Path,default=ROOT/'models/bpe/cpu_seq/merges.tsv');p.add_argument('--backend',choices=['cpu-seq','cpu-mt','cuda-naive','cuda-opt'],default='cpu-seq')
    p.add_argument('--prompt',required=True);p.add_argument('--max-new-tokens',type=int,default=32);p.add_argument('--temperature',type=float,default=0);p.add_argument('--top-k',type=int,default=0);p.add_argument('--top-p',type=float,default=1);p.add_argument('--seed',type=int,default=1337);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    exe=a.build_dir.resolve()/('data_generate.exe' if platform.system()=='Windows' else 'data_generate')
    # File avoids platform argv Unicode conversion and Windows command line size limits.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'prompt.bin';f.write_bytes(a.prompt.encode('utf-8'))
        cmd=[str(exe),'--weights',str(a.weights.resolve()),'--merges',str(a.merges.resolve()),'--backend',a.backend,'--prompt-file',str(f),'--max-new-tokens',str(a.max_new_tokens),'--temperature',str(a.temperature),'--top-k',str(a.top_k),'--top-p',str(a.top_p),'--seed',str(a.seed),'--workers',str(a.workers)]
        r=json.loads(subprocess.check_output(cmd,text=True))
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    print((bytes.fromhex(r['prompt_hex'])+bytes.fromhex(r['continuation_hex'])).decode('utf-8',errors='replace'))
    print(f'\n[{r["backend"]} | {len(r["prompt_ids"])} prompt tokens | {len(r["generated_ids"])} generated | {r["stop_reason"]}]')
if __name__=='__main__':main()
