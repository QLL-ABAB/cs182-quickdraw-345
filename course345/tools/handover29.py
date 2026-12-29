"""Create an offline experiment handover from the local, already synced snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / "course345"
DEFAULT = ROOT.parent / "CS182-345" / "交接_1229"
NAME = "CS182-QuickDraw-345-Antigravity"
TEXT = set(".py .md .txt .yaml .yml .json .toml .jsonl .csv .tsv .sh .ipynb .js .cjs .mjs .html .template .css .log .out .err .done .sha256 .ps1".split())
MODELS = set(".pt .pth .pkl .joblib .safetensors .onnx".split())
OTHER = set(".svg .pdf .png .jpg .jpeg .webp".split())
SKIP = set(".git .check .pytest_cache .ruff_cache .venv __pycache__ node_modules deps cache check_extract raw external".split())
SENSITIVE = re.compile(
    rb"-----BEGIN (?:\w+ )?PRIVATE KEY-----|(?:ghp_|github_pat_|sk-)[a-zA-Z0-9_-]{20,}|"
    rb"(?i:bearer\s+[a-z0-9._-]{15,}|https?://[^\s/@]+:[^\s/@]+@|"
    rb"(?:api[_-]?key|password|access_token|secret_key)[\"']?\s*[:=]\s*[\"']?[a-z0-9_+/.-]{8,})"
)


def selected(p):
    r = p.relative_to(ROOT)
    if p.name.startswith(".") or p.name.lower() in {"state.pt","optimizer.pt","last_state.pt"}:
        return False
    if any(part in SKIP for part in r.parts) or p.is_symlink():
        return False
    if p.suffix in {".npz",".npy"}:
        if r.parent.as_posix()=="course345/outputs/aug29/policy" and p.name in {"geometry.npz","ink.npz","base.npz"}:
            return True
        # Model parameters, aggregate diagnostics, and compact evaluation outputs only.
        return ((r.parent.as_posix() == "course345/outputs" and
                 (p.name in {"geo.npz","hog.npz","confusion.npz","fold.npy"} or
                  p.name.startswith(("decisions_", "robust_")))) or
                (r.parent.as_posix() in {"course345/outputs/match","course345/outputs/bonus/paired"}) or
                r.as_posix() == "course345/outputs/bonus/trees.npz")
    return p.suffix.lower() in TEXT | MODELS | OTHER


def inventory():
    paths = set()
    for base in (ROOT,COURSE):
        for name in ("README.md", "requirements.txt", "data/README.md"):
            paths.add(base / name)
        for name in ("src","scripts","docs","tests","configs","notebooks","tools","study","web","outputs"):
            folder = base / name
            if not folder.is_dir() or folder.is_symlink() or folder.resolve()!=folder: continue
            for parent,dirs,files in os.walk(folder):
                parent = Path(parent)
                dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")
                           and not (parent/d).is_symlink() and (parent/d).resolve() == parent/d]
                if parent == ROOT / "outputs":
                    dirs[:] = [d for d in dirs if d in {"proxy","confirmation","smoke"}]
                if parent == COURSE / "outputs":
                    dirs[:] = [d for d in dirs if d not in {"train","val","test"}]
                for f in files:
                    p = parent/f
                    if selected(p): paths.add(p)
    paths.add(ROOT/'ANTIGRAVITY_29.md')
    paths.update(COURSE.glob("*.html"))
    paths.add(COURSE / "data/processed/split_ids.json")
    for p in sorted(paths):
        if p.resolve() != p or not p.is_file() or not p.resolve().is_relative_to(ROOT):
            raise ValueError(f"Required file missing or unsafe link: {p.name}")
        yield p


def contents(p):
    data = p.read_bytes()
    if p.suffix.lower() in TEXT:
        lower = data.lower()
        if any(k in lower for k in (b"private key",b"ghp_",b"github_pat_",b"sk-",b"bearer",b"http",b"api",b"password",b"access_token",b"secret_key")):
            if SENSITIVE.search(data):
                raise ValueError(f"Potential secret in {p.relative_to(ROOT)}, inspect before exporting")
        if b'users' in lower:
            data = re.sub(rb"(?i)[a-z]:[\\/]+users[\\/]+[^\\/\s\"']+",b"~",data)
        if b'/home/' in data:
            data = re.sub(rb"/home/[a-zA-Z0-9._-]+/",b"~/",data)
        if b'wxid_' in data:
            data = re.sub(rb"wxid_[A-Za-z0-9_]+", b"REDACTED",data)
        if p.suffix == ".json":
            json.loads(data)
    return data


def verify(zpath):
    with ZipFile(zpath) as z:
        names = z.namelist()
        digests = json.loads(z.read("HANDOVER.json"))["sha256"]
        if "course345/docs/handover_history29.md" not in digests:
            raise ValueError("Missing handover documentation")
        if len(names)!=len(set(names)) or set(names)!=set(digests)|{"HANDOVER.json"}:
            raise ValueError("Manifest mismatch")
        for name,h in digests.items():
            if name.startswith("/") or ":" in name or "\\" in name or ".." in name.split("/"):
                raise ValueError("Unsafe artifact path")
            if hashlib.sha256(z.read(name)).hexdigest() != h:
                raise ValueError(f"Corrupt entry {name}")
        prefix = "course345/outputs/"
        for arm in ('base','geometry','ink'):
            sub=prefix+'aug29/'+arm+'/'
            if sub+'config.json' in digests and prefix+'aug29/initial50.pt' in digests:
                assert json.loads(z.read(sub+'config.json'))['optimizer_start_sha256']==digests[prefix+'aug29/initial50.pt']
            if sub+'model.pt' in digests:
                assert json.loads(z.read(sub+'frozen.json'))['sha256']==digests[sub+'model.pt']
                fr=prefix+'aug29_fusion/'+arm+'/results.json'
                if fr in digests:assert json.loads(z.read(fr))['sha256']==digests[sub+'model.pt']
        latest=prefix+'stroke29/weight_hashes.json'
        if latest in digests:
            for rel,h in json.loads(z.read(latest)).items():
                leaf=prefix+'stroke29/'+rel
                if digests.get(leaf)!=h:raise ValueError(f"Missing or corrupt model {leaf}")
                folder,filename=rel.split('/')
                params=json.loads(z.read(prefix+'stroke29/'+folder+'/frozen.json'))
                expected=(params[filename[:-3]]['sha256'] if folder.startswith('control_')
                          else params['sha256'][filename[:-3]] if folder=='wait'
                          else params['sha256'])
                if expected!=h: raise ValueError(f"Frozen model differs for {leaf}")
        for file,h in json.loads(z.read(prefix+"frozen.json"))["weights"].items():
            if digests[prefix+file]!=h: raise ValueError(file)
        for name in names:
            if name.startswith(prefix+"l40s_") and name.endswith("/frozen.json"):
                model=name[:-len("frozen.json")]+"model.pt"
                if model in digests and digests[model]!=json.loads(z.read(name))["sha256"]:
                    raise ValueError(f"Checkpoint mismatch {model}")
        if json.loads(z.read(prefix+"results.json"))["n"]!=103500:
            raise ValueError("Unexpected test split")


def run(out):
    out=out.resolve()
    if out.is_relative_to(ROOT): raise ValueError("Destination must be outside source tree")
    out.mkdir(parents=True,exist_ok=True)
    target=out/(NAME+".zip")
    tmp=out/(NAME+f".{os.getpid()}.partial")
    digest={}
    models=0
    with ZipFile(tmp,"w") as z:
        for p in inventory():
            name=p.relative_to(ROOT).as_posix()
            data=contents(p)
            digest[name]=hashlib.sha256(data).hexdigest()
            models+=int(p.suffix in MODELS or p.name in ("geo.npz","hog.npz","trees.npz"))
            z.writestr(name,data,compress_type=ZIP_DEFLATED if p.suffix in TEXT else ZIP_STORED,compresslevel=1)
        info=dict(local_snapshot=datetime.now().astimezone().isoformat(timespec="seconds"),
                  start_here="ANTIGRAVITY_29.md",model_files=models,sha256=digest)
        z.writestr("HANDOVER.json",json.dumps(info,ensure_ascii=False,indent=2),compress_type=ZIP_DEFLATED)
    verify(tmp)
    with tmp.open("rb") as f: h=hashlib.file_digest(f,"sha256").hexdigest()
    tmp.replace(target)
    target.with_suffix(".sha256").write_text(f"{h}  {target.name}\n", encoding="utf8")
    print(target, f"{len(digest)} files; {models} model files; {target.stat().st_size} bytes; verified",h)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dest",type=Path,default=DEFAULT)
    run(parser.parse_args().dest)
