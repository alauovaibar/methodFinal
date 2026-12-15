"""One-click reproduction of every number, table and figure in the paper.

    python run_all.py                 # everything (about 1 hour on an 8-core CPU)
    python run_all.py --stages figures  # re-draw figures/tables from the committed logs only
"""
import argparse
import json
import platform
import subprocess
import sys
import time

STAGES = ["retrieve", "cascade", "online", "attack", "figures"]


def env_info():
    import torch, sentence_transformers, faiss, bm25s, sklearn
    from cgcr.config import RESULTS, N_THREADS
    from cgcr.store import save_json
    save_json(dict(python=platform.python_version(), platform=platform.platform(),
                   cpu=platform.processor(), threads=N_THREADS, torch=torch.__version__,
                   sentence_transformers=sentence_transformers.__version__,
                   faiss=faiss.__version__, bm25s=bm25s.__version__, sklearn=sklearn.__version__),
              RESULTS / "env.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--datasets", nargs="+", default=None)
    a = ap.parse_args()
    from cgcr.config import DATASETS
    dsets = a.datasets or DATASETS
    t0 = time.time()
    if "retrieve" in a.stages:
        env_info()
        for d in dsets:  # separate process per dataset: memory is released between datasets
            subprocess.run([sys.executable, "-m", "cgcr.stage_retrieve", d], check=True)
    if "cascade" in a.stages:
        from cgcr.stage_cascade import run as run_cascade
        run_cascade(dsets)
    if "online" in a.stages:
        for d in dsets:
            subprocess.run([sys.executable, "-m", "cgcr.stage_online", d], check=True)
    if "attack" in a.stages:
        from cgcr.stage_attack import run as run_attack
        run_attack()
    if "figures" in a.stages:
        from cgcr.stage_figures import run as run_figures
        run_figures()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
