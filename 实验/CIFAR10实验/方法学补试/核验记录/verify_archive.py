"""Run archived checks in place; only logs and fingerprints are written to the run directory."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
CIFAR = HERE.parents[1]
ROOT = CIFAR.parent
TOY = ROOT / "样例实验"
RECHECK = CIFAR / "采样器复核"
B, C, ENRICH = [RECHECK / x for x in ("分叉与采样", "生成干预", "目标富集")]

# Each row records which layers of the evidence chain are actually exercised.
TESTS = (
    ("toy_tests", TOY, "-m unittest -v test_diffusion.py test_projection.py", "unit_tests", "toy implementation and projection unit tests"),
    ("toy_main_tsne", TOY, "tsne_projection.py results --verify", "fingerprints+projection_rebuild", "main archive; regenerate two coordinates and figures from stored activations"),
    ("toy_pilot_tsne", TOY, "tsne_projection.py pilot_run_3500 --verify", "fingerprints+projection_rebuild", "pilot archive; regenerate two coordinates and figures from stored activations"),
    ("toy_blind", TOY, "盲评/make_packet.py --verify", "packet_rebuild", "anonymous packet integrity, no human judgements"),
    ("cifar_controls_unit", CIFAR / "阴性对照", "-m unittest -v test_controls", "unit_tests", "negative control code tests"),
    ("cifar_controls", CIFAR / "阴性对照", "probes.py --verify", "saved_predictions_statistics", "archived random-weights and permuted-label control predictions"),
    ("cifar_channel", CIFAR / "信道对照", "channel_control.py --verify", "saved_predictions_statistics", "matched-channel control, 36 conditions"),
    ("cifar_extra", CIFAR, "核对补充结果.py", "model_rescore+saved_predictions_statistics", "AE/VAE encoder and probe inference; archived DDPM noise-seed predictions, per-class counts"),
    ("branch_tests", B, "-m unittest -v test_sampling", "unit_tests", "B sampling components"),
    ("branch_scores", B, "report.py --verify", "fingerprints+evaluator_rescore+cluster_statistics", "new 1024 and old 768 branch endpoints, matched sampler outputs, root-level bootstrap"),
    ("intervention_tests", C, "-m unittest -v test_intervention", "unit_tests", "C paired edits and statistics"),
    ("intervention_scores", C, "analyze.py --verify", "fingerprints+evaluator_rescore+cluster_statistics", "early window, all archived dose/direction endpoint images"),
    ("intervention_windows", C, "compare_windows.py --verify", "evaluator_rescore+cluster_statistics", "paired early versus late windows on fixed roots, late endpoint rescoring"),
    ("enrichment_tests", ENRICH, "-m unittest -v test_conditional", "unit_tests", "neutral endpoint selection"),
    ("enrichment_scores", ENRICH, "conditional.py --verify", "fingerprints+evaluator_rescore+cluster_statistics", "256 neutral and 512 edited endpoint images; selection and paired strata, no new DDPM sampling"),
    ("cifar_main", HERE, "verify_main_tables.py", "saved_predictions_statistics", "44 probes and 16 embeddings, in-memory comparison of paired and neighbor tables"),
    ("branch_replay", B, "replay.py", "ddpm_model_reexecution", "32 original roots and 32 branch paths at t=200, same MPS precision"),
    ("intervention_replay", C, "verify_replay.py", "ddpm_model_reexecution", "32 roots, four early-window conditions, 128 endpoint images, same MPS precision"),
)
SKIP = {".venv", "__pycache__", ".matplotlib", "方法学补试", "跨检查点复核"}

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

def fingerprint():
    result = {}
    for start in (CIFAR, TOY):
        for dp, dirs, files in os.walk(start):
            dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("."))
            for file in sorted(files):
                path = Path(dp) / file
                if file.startswith(".") or path.is_symlink():
                    continue
                with path.open("rb") as f:
                    result[str(path.relative_to(ROOT))] = hashlib.file_digest(f, "sha256").hexdigest()
    return result

def execute(rows, dest):
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=cache, MPLBACKEND="Agg",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        for name, work, args, kind, coverage in rows:
            python = (TOY if work == TOY else CIFAR) / ".venv/bin/python"
            cmd = [str(python), *args.split()]
            t0 = time.monotonic()
            now = datetime.now(timezone.utc).isoformat()
            print("BEGIN", name, flush=True)
            with (dest / (name + ".log")).open("wb") as log:
                done = subprocess.run(cmd, env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False)
            record = dict(name=name, workdir=str(work.relative_to(ROOT)), command=[str(python.relative_to(ROOT)), *cmd[1:]],
                          kind=kind, coverage=coverage, start_utc=now, elapsed_seconds=round(time.monotonic()-t0,3),
                          returncode=done.returncode, log_sha256=sha256((dest / (name + ".log")).read_bytes()).hexdigest())
            dump(dest / (name + ".json"), record)
            print("END", name, "returncode", done.returncode, flush=True)

def finish(dest):
    before = json.loads((dest / "before.json").read_text())
    after = fingerprint()
    dump(dest / "after.json", after)
    changed = sorted(k for k in before.keys()|after.keys() if before.get(k) != after.get(k))
    records = []
    for name, *_ in TESTS:
        p = dest / (name + ".json")
        if not p.exists():
            raise ValueError("Missing check " + name)
        rec = json.loads(p.read_text())
        if sha256((dest / (name + ".log")).read_bytes()).hexdigest() != rec["log_sha256"]:
            raise ValueError("Changed output log " + name)
        records.append(rec)
    result = dict(execution_notes=["Toy t-SNE rebuilds the projection from archived activations. No toy DDPM retraining.",
                                   "DDPM replay covers only the recorded root/endpoint subset on the original Apple MPS backend; no full B/C regeneration.",
                                   "Old enrichment rescoring uses original trajectories. Returned intervals condition on the selected roots and fixed directions."],
                  scope="All nonhidden regular files under CIFAR10实验 and 样例实验 except the excluded directories. Code, inputs, original reports and artifacts included.", excluded_directories=sorted(SKIP),
                  regular_files_before=len(before), regular_files_after=len(after), changed_paths=changed,
                  all_pass=not changed and all(row["returncode"]==0 for row in records), checks=records)
    dump(dest / "run.json", result)
    print("files",len(before),len(after),"changed",len(changed),"all_pass", result["all_pass"])
    return 0 if result["all_pass"] else 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "main", "replay", "finish"))
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.phase=="first":
        if (args.out / "before.json").exists():
            raise ValueError("Use a fresh output directory for each run")
        dump(args.out / "before.json",fingerprint())
        execute([row for row in TESTS if row[0] != "cifar_main" and row[3] != "ddpm_model_reexecution"], args.out)
    elif args.phase=="main":
        if not (args.out / "before.json").is_file():
            raise ValueError("Run first phase before main")
        execute([row for row in TESTS if row[0] == "cifar_main"], args.out)
    elif args.phase=="replay":
        if not (args.out / "before.json").is_file():
            raise ValueError("Run first phase before replay")
        execute([row for row in TESTS if row[3] == "ddpm_model_reexecution"], args.out)
    else:
        raise SystemExit(finish(args.out))
