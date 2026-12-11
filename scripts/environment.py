import json, os, platform, shutil, subprocess, sys
from datetime import datetime, timezone

def command(*args):
    if not shutil.which(args[0]):
        return {'status':'NOT AVAILABLE'}
    try:
        p=subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {'returncode':p.returncode,'stdout':p.stdout.strip(),'stderr':p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'status':'ERROR','detail':str(exc)}

def main():
    result={'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'platform':platform.platform(),
            'cpu':platform.processor(), 'logical_cpus':os.cpu_count(), 'python':sys.version,
            'git':command('git','rev-parse','HEAD'), 'cmake':command('cmake','--version'),
            'compiler':command('g++','--version'), 'nvcc':command('nvcc','--version'),
            'nvidia_smi':command('nvidia-smi'), 'nsys':command('nsys','--version'),
            'ncu':command('ncu','--version'), 'compute_sanitizer':command('compute-sanitizer','--version')}
    if os.path.exists('/proc/cpuinfo'):
        with open('/proc/cpuinfo',encoding='utf-8') as f:
            result['cpu_model']=next((l.split(':',1)[1].strip() for l in f if l.startswith('model name')),None)
    if os.path.exists('/proc/meminfo'):
        with open('/proc/meminfo',encoding='utf-8') as f:
            result['ram']=f.readline().strip()
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
