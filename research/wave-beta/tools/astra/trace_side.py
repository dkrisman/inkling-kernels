"""Trace one side-server process using the production environment, with output in scratch."""

import argparse
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request


HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8011"
MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"


def chat_bench():
    os.environ["OMLX_URL"] = URL
    spec = importlib.util.spec_from_file_location("local_chat_bench", Path.home() / "infra/bench/chat_bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.BASE == URL
    return module


def check_free():
    for port, state in ((8011, "LISTEN"), (8000, "ESTABLISHED")):
        found = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", f"-sTCP:{state}"], capture_output=True)
        if found.returncode != 1:
            raise RuntimeError(f"port {port} has activity or could not be checked")
    listing = subprocess.check_output(["ps", "-Ao", "pid=,args="], text=True)
    terms = ("decode_bench.py", "chaincost.py", "inmodel_ab.sh", "ab_host.sh", "capture_depth3.sh",
             "trace_prod.sh", "chat_bench.py", "xctrace record")
    for line in listing.splitlines():
        if any(term in line for term in terms) and "import subprocess" not in line:
            raise RuntimeError(f"another benchmark may be active (PID {line.split()[0]})")


def trace(bench, server, destination, prompt_name, prompt):
    base = destination / prompt_name
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(bench.run, MODEL, prompt, 2048)
        time.sleep(2.4)
        record = ["xctrace", "record", "--template", "Metal System Trace", "--attach", str(server.pid),
                  "--time-limit", "2500ms", "--output", str(base) + ".trace"]
        with (destination / f"{prompt_name}-record.log").open("w") as log:
            status = subprocess.run(record, stdout=log, stderr=subprocess.STDOUT, timeout=80).returncode
        result = request.result()
        print(json.dumps({"prompt": prompt_name, "record_status": status, **result}), flush=True)
        if not Path(str(base) + ".trace").exists():
            raise RuntimeError(f"Metal recording failed (status {status})")
    for table, suffix in (("metal-gpu-intervals", ""), ("metal-application-command-buffer-submissions",
                                                        "-metal-application-command-buffer-submissions")):
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{table}"]'
        with Path(str(base) + suffix + ".xml").open("w") as rows:
            subprocess.run(["xctrace", "export", "--input", str(base) + ".trace", "--xpath", xpath],
                           stdout=rows, check=True, timeout=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompts", nargs="+", default=["code", "prose", "explain", "longctx"])
    args = parser.parse_args()
    check_free()
    args.out.mkdir(exist_ok=False)
    bench = chat_bench()
    prompts = dict(bench.PROMPTS, longctx=bench.long_context_prompt())
    env = dict(os.environ, INKLING_PROBE="4", INKLING_PROBE_EVENTS=str(args.out.resolve() / "events"),
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
               PYTHONDONTWRITEBYTECODE="1")
    if env.get("INKLING_GATE") != "full" or "LIVE_KERNELS" not in env:
        raise RuntimeError("source tools/live_env.sh before running")
    # Start only after the port check and release only the process started here.
    with (args.out / "server.log").open("w") as log:
        command = [str(HERE / "kernels/tools/side.sh"), env["LIVE_KERNELS"]]
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(90):
                if server.poll() is not None:
                    raise RuntimeError(f"side server exited with {server.returncode}")
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=1) as health:
                        if health.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("side server did not come up")
            listener = subprocess.check_output(["lsof", "-t", "-iTCP:8011", "-sTCP:LISTEN"], text=True)
            if listener.strip() != str(server.pid):
                raise RuntimeError("side server does not own the listener")
            print("warming", flush=True)
            for name in args.prompts:
                bench.run(MODEL, prompts[name], 128)
            for name in args.prompts:
                trace(bench, server, args.out, name, prompts[name])
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
