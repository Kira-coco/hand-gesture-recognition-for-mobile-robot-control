"""Optional: restore the complete original HaGRID archive and prepare its manifest."""
from pathlib import Path
import hashlib,subprocess,sys,urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gesture_robot.common import configure_runtime
configure_runtime()
URL="https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/40b00da827c57b98efb5bc73f5abf49307c713d4/hagrid-sample-30k-384p.zip"
EXPECTED="575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
SIZE=1009688861
folder=ROOT/"downloads";folder.mkdir(exist_ok=True)
dest=folder/"hagrid-sample-30k-384p.zip"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
if dest.exists():
    if dest.stat().st_size!=SIZE or sha(dest)!=EXPECTED:
        raise RuntimeError("Existing archive differs from the verified dataset. Rename it and retry.")
else:
    part=dest.with_suffix(".zip.part")
    if part.exists():raise RuntimeError("A partial download exists. Rename it and retry.")
    print("Downloading the optional full dataset, about 1 GB...",flush=True)
    with urllib.request.urlopen(URL,timeout=90) as response,part.open("xb") as stream:
        while True:
            block=response.read(1024*1024)
            if not block:break
            stream.write(block)
    if part.stat().st_size!=SIZE or sha(part)!=EXPECTED:
        raise RuntimeError("Archive verification failed. The partial file remains for inspection.")
    part.replace(dest)
subprocess.run([sys.executable,str(ROOT/"scripts/prepare_dataset.py"),"--archive",str(dest)],check=True)
