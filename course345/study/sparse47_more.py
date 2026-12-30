from study.sparse47 import pack,shutil,D
import time
for i in range(120):
    if (D/'test.order128.json').exists():break
    time.sleep(3)
if (D/'test.order128.json').exists() and shutil.disk_usage('.').free<19*2**30:
    pack('train.aug128')
