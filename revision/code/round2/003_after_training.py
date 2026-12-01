"""Run preregistered fixed-checkpoint diagnostics after BOTH fits, never retry."""
import time,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
deadline=time.time()+3600
while not all((root/f'controller_{seed}/complete.json').is_file() for seed in (41101001,41101002)):
    if time.time()>deadline:raise TimeoutError('Fits did not complete within bounded wait; no substitute')
    time.sleep(5)
for seed in (41101001,41101002):
    subprocess.run([sys.executable,str(root/'neural22.py'),'forced','--seed',str(seed)],check=True)
