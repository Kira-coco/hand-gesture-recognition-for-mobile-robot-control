"""Project paths and runtime caches for the relocatable group package."""
from __future__ import annotations
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
COMMAND_MAPPING={"like":"FORWARD","peace":"LEFT","fist":"RIGHT","palm":"STOP"}
COMMANDS=("FORWARD","LEFT","RIGHT","STOP","NO_COMMAND")

def configure_runtime(root:Path=ROOT)->None:
    root=Path(root).resolve()
    cache=root/".cache"
    locations={"PIP_CACHE_DIR":"pip","HF_HOME":"huggingface","TORCH_HOME":"torch",
        "MPLCONFIGDIR":"matplotlib","IPYTHONDIR":"ipython","JUPYTER_CONFIG_DIR":"jupyter/config",
        "JUPYTER_DATA_DIR":"jupyter/data","JUPYTER_RUNTIME_DIR":"jupyter/runtime",
        "PYTHONPYCACHEPREFIX":"pycache","TEMP":"tmp","TMP":"tmp"}
    for name,subdir in locations.items():
        folder=cache/subdir;folder.mkdir(parents=True,exist_ok=True);os.environ[name]=str(folder)
    os.environ["PROJECT2_ROOT"]=str(root)
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    os.environ.setdefault("GLOG_minloglevel","2")
    sys.pycache_prefix=str(cache/"pycache")
    tempfile.tempdir=None
    for directory in ("models","reports","data/processed/stage1"):
        (root/directory).mkdir(parents=True,exist_ok=True)
