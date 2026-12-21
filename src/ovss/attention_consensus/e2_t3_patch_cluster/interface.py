"""Read the existing E2-T3 manifests and route only the visual cache and outputs."""
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = HERE.parent / "e2_t3" / "run.sh"
ORIG = Path(os.getenv("BASE_MANIFEST_ROOT", "configs/attention_consensus_e2_t3")).resolve()
TAG = os.getenv("TAG", "k12")
if not re.fullmatch(r"[A-Za-z0-9_-]+", TAG):
    raise ValueError("TAG must be a simple directory name")
DEST = ROOT / "outputs" / "ah_consensusalign_multiview" / "e2_t3_patch_cluster" / TAG
if (ROOT / "outputs").resolve() not in DEST.resolve().parents:
    raise ValueError("Invalid output path")
MODES = os.getenv("MODES", "size random partition").split()
HEAD = re.compile(r"(?:^|[_/-])head[_-]?(\d{1,2})\.(?:pt|pth)$", re.I)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def manifest(split, mode):
    path = ORIG / split / "e2_t3.json"
    cfg = json.loads(path.read_text())
    heads = {}
    texts = []
    def convert(x):
        if isinstance(x, dict):
            return {key: convert(value) for key, value in x.items()}
        if isinstance(x, list):
            return [convert(v) for v in x]
        if not isinstance(x, str) or not x or len(x) > 1024:
            return x
        m = HEAD.search(x)
        if not m and "/" not in x and not x.endswith((".pt",".pth",".npy",".json",".txt",".npz",".csv")):
            return x
        f = Path(x).expanduser()
        choices = [ROOT / f, path.parent / f]
        src = next((p.resolve() for p in choices if p.exists()), None)
        if m:
            h = int(m[1])
            if not src or not src.is_file():
                raise FileNotFoundError(f"{path}: missing baseline head {x}")
            if h in heads and heads[h] != src:
                raise ValueError(f"Conflicting head {h}: {path}")
            heads[h] = src
            return str(DEST / mode / "cache" / split / f"head{h:02d}.pt")
        if x.endswith((".pt", ".pth", ".npy", ".npz")):
            if not src:
                raise FileNotFoundError(f"Unresolved baseline asset {x} in {path}")
            texts.append(src)
        return str(src) if src else x
    out = convert(cfg)
    if set(heads) != set(range(12)) or len(set(heads.values())) != 12:
        raise ValueError(f"{path}: require 12 distinct head00.pt ... head11.pt paths, got {sorted(heads)}")
    if len(set(texts)) < 3:
        raise ValueError(f"{path}: expected at least three non-head feature paths; check text cache")
    return out, heads


def runner(mode, stage=None):
    # Use the existing stage implementation. Rebind two paths in memory only.
    src = BASE.read_text()
    target = DEST / mode
    env = dict(os.environ)
    out_name = os.getenv("BASE_OUT_VAR","OUT_ROOT")
    config_name = os.getenv("BASE_MANIFEST_VAR","MANIFEST_ROOT")
    if out_name == config_name or not all(re.fullmatch("[A-Z][A-Z0-9_]*", s) for s in (out_name,config_name)):
        raise ValueError("Invalid baseline variable names")
    for name, directory in [(out_name, target / "fit"), (config_name, target / "manifests")]:
        stripped = re.sub(r"(?m)^[ \t]*(?:export[ \t]+)?" + name + r"=.*$", "", src)
        if not re.search(r"\$\{?" + name + r"\b", stripped):
            raise ValueError(f"{BASE} does not use {name}. Check baseline path variables before running.")
        # The historical launcher has standalone definitions. Fail on unfamiliar assignments.
        pattern = r"(?m)^[ \t]*(?:export[ \t]+)?" + name + r"=(.*)$"
        found = re.findall(pattern, src)
        if len(found) > 1 or any(";" in s or "&&" in s for s in found):
            raise ValueError(f"Ambiguous assignment to {name} in {BASE}")
        env["PC_" + name] = env[name] = directory.relative_to(ROOT).as_posix()
        src = re.sub(pattern, name + '="$PC_' + name + '"', src)
    # bash -c sets $0 to BASE. Preserve path discovery via BASH_SOURCE[0].
    src = src.replace('${BASH_SOURCE[0]}', '$0').replace('${BASH_SOURCE}', '$0')
    if "BASH_SOURCE" in src or re.search(r"(?:outputs/ah_consensusalign_multiview/e2_t3(?:/|[\s\"']|$)|configs/attention_consensus_e2_t3(?:/|[\s\"']|$))", src):
        raise ValueError(f"{BASE}: unresolved hard-coded baseline paths. Inspect launch settings.")
    if stage is None:
        subprocess.run(["bash", "-n", "-c", src], check=True)
        for s in ("train", "alignment", "classes", "ovss", "summary"):
            if s not in src:
                raise ValueError(f"Unknown baseline stage: {s}")
        return
    if stage not in ("train", "alignment", "classes", "ovss", "summary"):
        raise ValueError(stage)
    for split in ("train", "val"):
        file = target / "manifests" / split / "e2_t3.json"
        cfg, _ = manifest(split, mode)
        if not file.exists() or json.loads(file.read_text()) != cfg:
            raise ValueError(f"Run prepare first. Missing or stale manifest: {file}")
        for h in range(12):
            if not (target / "cache" / split / f"head{h:02d}.pt").is_file():
                raise FileNotFoundError("Incomplete cluster cache, run prepare")
    print(f"[{mode}] {stage} {out_name}={env[out_name]} {config_name}={env[config_name]}", flush=True)
    subprocess.run(["bash", "-c", src, str(BASE), stage], cwd=ROOT, env=env, check=True)
