"""Where chat_bench.py lives: $INKLING_BENCH, else the repo's bench/ (release tree), else release/bench/
(the development repository)."""
import os


def bench_dir():
    env = os.environ.get("INKLING_BENCH")
    if env:
        return env
    repo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")
    if os.path.isfile(os.path.join(repo, "chat_bench.py")):
        return repo
    return os.path.join(os.path.dirname(repo), "release", "bench")
