"""Run the brief's unmodified 256-step stock comparison on two isolated checkouts."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from combined_ab import NEON, OFF
from trace_side import check_free

check_free()
for name, folder, switches in (("live","control-kernels",OFF),("both","combined-kernels",NEON)):
    repo=HERE/folder
    with tempfile.TemporaryDirectory(dir=HERE,prefix="canonical-logits-") as work:
        env=dict(os.environ,**switches,TMPDIR=work,HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                 INKLING_HEAD2="4096" if name=="both" else "0")
        res=subprocess.run([sys.executable,"-IB","check_logits.py","--kernels",env["LIVE_KERNELS"]],
                           cwd=repo,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(name,res.stdout.strip(),sep="\n",flush=True)
        res.check_returncode()
