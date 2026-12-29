from pathlib import Path
import time,sys,subprocess
script=Path("course345/study/kd30_sync.py")
work=Path("course345/outputs/kd30")
for i in range(1440):
    if (work/'student/test.npz').exists() and (work/'student/manifest.json').exists():
        break
    if "Traceback" in (work/'kd30.log').read_text(errors='replace'):
        break
    time.sleep(10)
subprocess.run([sys.executable,"-u",str(script),"--client",str(Path('../auto/offline-queue/l40s_exec.py').resolve()),'--watch','1200'],check=True)
