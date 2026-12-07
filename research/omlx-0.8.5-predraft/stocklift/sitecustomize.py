# E99: stock oMLX 0.8.5 (no inkling-kernels hook) with only the batched predraft's context_copy gate removed
# (nativepre.install()). PYTHONPATH=<this dir>.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import logging
logging.basicConfig()
import nativepre
print("E99 stocklift:", nativepre.install(), file=sys.stderr, flush=True)
