"""Running a batch: every episode of a batch configuration (config.py), a few at a time, to the end.

    <runs_dir>/<batch name>/
        batch.json                      the frozen configuration (config.freeze)
        index.jsonl                     one line per finished episode: what it was, how it ended, the sealed file and its hash
        <task>__<robot>__<model>__NN/   an episode that is running or was interrupted (runner.py describes its files)
        <task>__<robot>__<model>__NN.tar   a finished episode, sealed into one file (records.seal)

Starting the same batch again continues it: sealed episodes are skipped, a finished but unsealed one is sealed, an interrupted one
is resumed from its checkpoint, the rest are started. Nothing but `machine` may differ from what was frozen.

The model tools log in once per machine, in their own folders under the cache directory (machine.model_home: own), so a batch
neither reads nor writes the user's personal Claude Code or Codex history; `preflight` says how when the login is missing.
"""
import json
import os
import shutil
import subprocess
import threading
import time

from .. import cores as cores_
from . import config, records, runner
from .agent.util import sha_file

ROOT = runner.ROOT
INDEX = "index.jsonl"
HOME_VARS = dict(claude_code="CLAUDE_CONFIG_DIR", codex="CODEX_HOME")
LOGIN_CHECK = dict(claude_code=["auth", "status"], codex=["login", "status"])


def tool_home(cfg, harness):
    """The folder a model tool keeps its login and sessions in for this machine, or None for the user's own."""
    if cfg["machine"].get("model_home", "own") == "user":
        return None
    c = cfg["machine"]["cache_dir"]
    return os.path.join(c if os.path.isabs(c) else os.path.join(ROOT, c), "model_tools", harness)


RENDER_GPU_GB = 18.0        # GPU memory one episode's render process holds from its prewarm on (S01, 1280 x 720, OptiX on an A100: 14 to 16.5 GB measured)


def gpu_table():
    """{GPU index: (total GB, free GB)} from nvidia-smi, or {} when it cannot be asked."""
    try:
        txt = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        return {int(a): (float(b) / 1024.0, float(c) / 1024.0) for a, b, c in (line.split(",") for line in txt.strip().splitlines())}
    except Exception:                                           # no NVIDIA GPU or no nvidia-smi: nothing to check here
        return {}


DEPTH_THREADS = 4           # threads one episode may use for the rays of a depth picture


def depth_threads(cfg, cores=None):
    """Threads an episode of this batch uses for a depth picture: the cores the batch may use (roboaide/cores.py: at most 32, with
    headroom, of those this process may use) shared among the episodes that run side by side, at most DEPTH_THREADS. The picture does not depend on the number."""
    cores = int(cores or cores_.cores(quiet=True))
    return max(1, min(DEPTH_THREADS, cores // max(1, int(cfg["machine"]["parallel"]))))


def cpu_notes(cfg, cores=None):
    """A line for the plan: what the episodes that run side by side take of the CPU. One episode uses one core while the world
    runs and, while the world stands still, up to depth_threads for a depth picture or what the model's own code starts; the
    render process works on the GPU. Nothing is refused."""
    given = cores
    cores = int(cores or cores_.cores(quiet=True))
    k = min(int(cfg["machine"]["parallel"]), len(config.episodes(cfg)))
    return [f"CPU: {cores} cores; {k} episode(s) at a time, each one core for the simulation and {depth_threads(cfg, cores)} thread(s) for a depth picture"
            + ("" if given else f" (cores: {cores_.choose()[1]})") + (". MORE EPISODES THAN CORES: they will slow each other down" if k > cores else "")]


def gpu_notes(cfg, table=None):
    """Lines for the plan: how much GPU memory the episodes that run side by side take for rendering on each GPU, and what is there.
    Every episode with Blender images holds about RENDER_GPU_GB for its render process from its prewarm (while the opening plays) on. Nothing is refused
    here: a render process that does not get its memory ends its episode as a harness fault, which is not counted and can be
    resumed. `table`: as gpu_table() returns it (tests pass their own)."""
    mach, dev = cfg["machine"], cfg["dev"]
    if dev.get("images") == "mujoco" or dev.get("robot") == config.STAND_IN:
        return []
    table = gpu_table() if table is None else table
    gpus = mach["gpu"] if isinstance(mach["gpu"], list) else [mach["gpu"]]
    slots = {}
    for slot in range(min(int(mach["parallel"]), len(config.episodes(cfg)))):
        slots[gpus[slot % len(gpus)]] = slots.get(gpus[slot % len(gpus)], 0) + 1
    notes = []
    for g, k in sorted(slots.items()):
        if g not in table:
            if table:
                notes.append(f"GPU {g}: not listed by nvidia-smi (it lists {sorted(table)})")
            continue
        total, free = table[g]
        need = k * RENDER_GPU_GB
        notes.append(f"GPU {g}: {k} episode(s) at a time take about {need:.0f} GB for rendering; it has {total:.0f} GB, {free:.0f} GB free now"
                     + (f". NOT ENOUGH: about {int(free // RENDER_GPU_GB)} fit" if need > free else ""))
    return notes


def preflight(cfg):
    """[(what, problem)] for everything that would stop the batch before the first episode: a model tool that is not installed, does
    not run or is not logged in. Empty when the batch can start."""
    problems = []
    for h in sorted({cfg["models"][m]["harness"] for m in cfg["select"]["models"]}):
        binary = cfg["machine"]["claude" if h == "claude_code" else "codex"]
        if shutil.which(binary) is None:
            problems.append((h, f"the command {binary!r} was not found (set machine.{'claude' if h == 'claude_code' else 'codex'})"))
            continue
        home = tool_home(cfg, h)
        env = dict(os.environ, **({HOME_VARS[h]: home} if home else {}))
        if home:
            os.makedirs(home, mode=0o700, exist_ok=True)
        try:                                                # does the command run at all (an npm install needs `node` on PATH)
            r = subprocess.run([binary, "--version"], env=env, capture_output=True, text=True, timeout=60)
            why = None if r.returncode == 0 else ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1]
        except (OSError, subprocess.TimeoutExpired) as e:
            why = str(e) or type(e).__name__
        if why is not None:
            problems.append((h, f"the command {binary!r} does not run: {why}"))
            continue
        try:
            r = subprocess.run([binary] + LOGIN_CHECK[h], env=env, capture_output=True, text=True, timeout=60)
            ok = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if not ok:
            login = "auth login" if h == "claude_code" else "login"
            how = f"{HOME_VARS[h]}={home} {binary} {login}" if home else f"{binary} {login}"
            problems.append((h, f"not logged in. Log in once on this machine with:  {how}"))
    return problems


def probe_models(cfg, binaries=None):
    """One short real request for every model of the selection (agent/model_tools.probe): [(model key, result)]. A model name the
    login does not offer, or a tool that refuses our flags, shows here in seconds and not after the first room is built.
    binaries: {harness: command}, for tests."""
    from .agent import model_tools
    out = []
    for key in cfg["select"]["models"]:
        m = cfg["models"][key]
        h = m["harness"]
        binary = (binaries or {}).get(h) or cfg["machine"]["claude" if h == "claude_code" else "codex"]
        spec = dict(kind=h, model=m["model"], **({"effort": m["effort"]} if m.get("effort") else {}))
        out.append((key, model_tools.probe(spec, binary, home=tool_home(cfg, h))))
    return out


def _index_line(ep, folder, tar):
    res = records.read_result(tar)
    g = res.get("grade") or {}
    return dict(ep, name=config.episode_name(ep), state=res.get("state"), terminated=g.get("terminated"), valid=g.get("valid"), success=g.get("success"),
                milestone_score=g.get("milestone_score"), efficiency=g.get("efficiency"), file=os.path.basename(tar), bytes=os.path.getsize(tar), sha256=sha_file(tar))


def run_episode(cfg, ep, folder, tasks_root, binary=None, extra_env=None):
    """Bring one episode of the batch to its sealed file. Returns the index line, or None when it could not be finished this time
    (it stays in its folder and the next start of the batch resumes it)."""
    name = config.episode_name(ep)
    d, tar = os.path.join(folder, name), os.path.join(folder, name + ".tar")
    if os.path.exists(tar):
        return _index_line(ep, folder, tar)
    model, mach, dev = cfg["models"][ep["model"]], cfg["machine"], cfg["dev"]
    if not os.path.isdir(d):
        budget = dict(wall_cap_s=float(mach["wall_limit_h"]) * 3600.0, **({"time_s": float(dev["budget_h"]) * 3600.0} if "budget_h" in dev else {}))
        so = dict(robot=ep["robot"], threads=mach["threads"], depth_threads=depth_threads(cfg), render_device=mach["render_device"],
                  render_cache=mach["render_cache"] if os.path.isabs(mach["render_cache"]) else os.path.join(ROOT, mach["render_cache"]), render_cache_gb=mach["render_cache_gb"],
                  **({"images": dev["images"]} if "images" in dev else {}))
        runner.prepare_run(os.path.join(tasks_root, ep["task"]), folder, episode=ep["episode"], run_id=name, motion=mach["motion"],
                           robot_agent=dict(kind=model["harness"], model=model["model"], **({"effort": model["effort"]} if model.get("effort") else {})),
                           scene_options=so, tool_profile=dev.get("profile"), overrides=dev.get("set"), budget=budget, formal=cfg["formal"])
    if runner.state(d) != "finished":
        binary = binary or mach["claude" if model["harness"] == "claude_code" else "codex"]
        runner.run_model_tool(d, resume=runner.state(d) == "interrupted", max_resumes=mach["max_resumes"], resume_wait_s=tuple(mach["resume_wait_s"]),
                                  binary=binary, home=tool_home(cfg, model["harness"]), extra_env=extra_env)
        if runner.state(d) != "finished":
            return None
    records.finish(d)
    records.seal(d, tar)
    if not records.check_sealed(d, tar):
        os.unlink(tar)
        raise RuntimeError(f"{name}: the sealed file does not match the folder; the folder is kept")
    shutil.rmtree(d)
    return _index_line(ep, folder, tar)


def run(cfg, tasks_root, binaries=None, say=print):
    """Run or continue a batch. `binaries`: {harness: command} to use instead of machine.claude / machine.codex (tests).
    Returns {"folder", "episodes", "sealed", "open": [names not finished this time]}."""
    folder = config.batch_dir(cfg, ROOT)
    config.freeze(cfg, folder, release=runner.code_version()["tree_sha"])
    eps = config.episodes(cfg)
    done = {}
    index_path = os.path.join(folder, INDEX)
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done[row["name"]] = row
                except ValueError:
                    pass
    todo = [e for e in eps if config.episode_name(e) not in done or not os.path.exists(os.path.join(folder, done[config.episode_name(e)]["file"]))]
    lock, open_names = threading.Lock(), []
    gpus = cfg["machine"]["gpu"] if isinstance(cfg["machine"]["gpu"], list) else [cfg["machine"]["gpu"]]

    def worker(slot):
        while True:
            with lock:
                if not todo:
                    return
                ep = todo.pop(0)
            name = config.episode_name(ep)
            t0 = time.time()
            try:
                row = run_episode(cfg, ep, folder, tasks_root, binary=(binaries or {}).get(cfg["models"][ep["model"]]["harness"]),
                                  extra_env=dict(CUDA_VISIBLE_DEVICES=str(gpus[slot % len(gpus)])))
            except Exception as e:                              # one episode's failure must not stop the batch
                row = None
                say(f"{name}: {type(e).__name__}: {e}")
            with lock:
                if row is None:
                    open_names.append(name)
                    say(f"{name}: not finished (left in its folder; start the batch again to resume it)")
                else:
                    with open(index_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    done[name] = row
                    say(f"{name}: {row['terminated']}  success={row['success']}  score={row['milestone_score']}  {round(time.time() - t0)} s  {row['bytes'] // 1024} KB")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(cfg["machine"]["parallel"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return dict(folder=folder, episodes=len(eps), sealed=sum(1 for e in eps if config.episode_name(e) in done), open=sorted(open_names))
