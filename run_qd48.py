"""Run the fixed QD48 job over a single interactive OpenSSH login. No password handling."""
from pathlib import Path
import base64
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "course345/study/qd48_ablate.py"
DEST = ROOT / "course345/outputs/top1_qd48"
REMOTE = "/root/gpufree-data/cs182_fast345_dec28"
PYTHON = "/root/miniconda3/envs/sim311/bin/python"
FILES = ("val_report.json", "test_report.json", "lock.json", "plan.json",
         "replay_val.npz", "replay_test.npz")

# This program is executed with the project interpreter on the Linux host.
WORKER = r'''
import fcntl, os, pathlib, subprocess, sys, time, hashlib
from pathlib import Path
root = Path.cwd()
dest = root / "runs/top1_qd48"
os.nice(14)
with (dest / "job.lock").open("a") as running:
    fcntl.flock(running, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(PYTHONPATH=str(root), TMPDIR=str(dest), CUDA_CACHE_PATH=str(dest / "cuda"),
                      OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      PYTHONDONTWRITEBYTECODE="1")
    for split in ("val","test"):
        if split=="val" and (dest/"lock.json").is_file() and (dest/"val_report.json").is_file():
            continue
        if split=="test" and (dest/"test_report.json").is_file():
            continue
        subprocess.run(["nvidia-smi","--query-gpu=name,memory.free,utilization.gpu","--format=csv"],check=True)
        free = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
        if min(map(int,free.split())) < 12500:
            raise RuntimeError("Insufficient free GPU memory. Retry when at least 12500 MiB is free.")
        subprocess.run([sys.executable,"-B","-u",str(dest/"qd48_ablate.py"),split],check=True,
                       pass_fds=(running.fileno(),))
    print("QD48 FINISHED",flush=True)
'''

BOOT = r'''
from pathlib import Path
import base64, fcntl, hashlib, os, subprocess, sys, time
root = Path.cwd()
assert root == Path(expected) and (root/"runs/top1_qd47/lock.json").is_file()
dest = root/"runs/top1_qd48"
assert dest.resolve()==dest
dest.mkdir(exist_ok=True)
assert all(not f.is_symlink() for f in dest.iterdir())
path = dest/"qd48_ablate.py"
log = dest/"job.log"
with (dest/"start.lock").open("a") as start:
    fcntl.flock(start, fcntl.LOCK_EX)
    if path.exists():
        assert path.read_bytes()==source, "Different QD48 script already exists. No files replaced."
    else:
        with path.open("xb") as f:
            f.write(source)
    with (dest/"job.lock").open("a") as check:
        try:
            fcntl.flock(check, fcntl.LOCK_EX|fcntl.LOCK_NB)
            active=False
        except BlockingIOError:
            active=True
    proc=None
    if not active and not (dest/"test_report.json").exists():
        with log.open("ab") as stream:
            proc=subprocess.Popen([sys.executable,"-B","-u","-c",worker],stdin=subprocess.DEVNULL,
                  stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print("QD48 worker PID",proc.pid,flush=True)
        time.sleep(1)
    elif active:
        print("Reconnected to the running QD48 experiment.",flush=True)
if log.exists():
    with log.open() as f:
        while True:
            chunk=f.read()
            if chunk:
                print(chunk,end="",flush=True)
            if proc is not None:
                if proc.poll() is not None:
                    print(f.read(),end="",flush=True)
                    if proc.returncode: raise SystemExit(proc.returncode)
                    break
            else:
                with (dest/"job.lock").open("a") as check:
                    try:
                        fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        break
                    except BlockingIOError: pass
            time.sleep(2)
for name in files:
    data=(dest/name).read_bytes()
    print("QD48FILE",name,hashlib.sha256(data).hexdigest(),base64.b64encode(data).decode(),flush=True)
'''

def payload():
    return (f"source={SOURCE.read_bytes()!r}\nworker={WORKER!r}\nfiles={FILES!r}\nexpected={REMOTE!r}\n"+BOOT).encode()

def receive(line, folder):
    _, name, digest, encoded = line.rstrip().split(b" ", 3)
    name = name.decode("ascii")
    if name not in FILES:
        raise ValueError("Unexpected result filename")
    buf = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(buf).hexdigest() != digest.decode("ascii"):
        raise ValueError("Transfer verification failed")
    if name.endswith(".json"):
        json.loads(buf)
    dst=folder/name
    if dst.exists() and dst.read_bytes()!=buf:
        raise FileExistsError(f"Local result differs, refusing to overwrite {dst}")
    if not dst.exists():
        dst.write_bytes(buf)
    return name

def main():
    if sys.argv[1:]==["--check"]:
        compile(payload(), "bootstrap", "exec")
        compile(WORKER, "worker", "exec")
        compile(SOURCE.read_bytes(), str(SOURCE), "exec")
        with tempfile.TemporaryDirectory() as t:
            line=b"QD48FILE plan.json "+hashlib.sha256(b"{}").hexdigest().encode()+b" e30=\n"
            assert receive(line,Path(t))=="plan.json"
        print("Local syntax and transfer checks passed. No remote connection made.")
        return
    command=input("请粘贴完整的 ssh -p 端口 用户名@主机 命令（不含密码），然后按回车\n> ").strip()
    match=re.fullmatch(r"ssh\s+-p\s+([0-9]{1,5})\s+([a-zA-Z0-9_][a-zA-Z0-9_.-]*@[a-zA-Z0-9.-]+)",command)
    if not match or not 1<=int(match[1])<=65535:
        raise SystemExit("命令格式不正确，未连接。")
    args=["ssh","-T","-o","ProxyCommand=none","-o","ProxyJump=none",
          "-o","ServerAliveInterval=20","-o","ServerAliveCountMax=6","-o","ConnectTimeout=15",
          "-p",match[1],match[2],f"cd {REMOTE} && exec {PYTHON} -B -u -"]
    DEST.mkdir(exist_ok=True,parents=True)
    received=set()
    print("请在 SSH 的 password 提示下输入密码。登录成功后将自动开始实验。",flush=True)
    with (DEST/"live.log").open("ab") as log, subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(payload())
            proc.stdin.close()
        except BrokenPipeError:
            raise SystemExit("SSH 登录未完成，或远程解释器未启动。")
        for line in proc.stdout:
            if line.startswith(b"QD48FILE "):
                name=receive(line,DEST)
                received.add(name)
                print("已核对",name,flush=True)
            else:
                log.write(line)
                log.flush()
                print(line.decode("utf-8","replace"),end="",flush=True)
        if proc.wait() or received!=set(FILES):
            raise SystemExit("连接或实验未完成。请查看上方错误。若任务仍在运行，重新登录可接回进度。")
    report=json.loads((DEST/"test_report.json").read_text())
    assert report["n"]==103500 and report["lock_sha"]==hashlib.sha256((DEST/"lock.json").read_bytes()).hexdigest()
    for k in ("plus","mean39","course","transfer","no_sx","no_hybrid","neither"):
        print(k,format(report["metrics"][k]["top1"]/report["n"],".4%"))
    print("结果已保存至",DEST)

if __name__=="__main__":
    main()
