import shlex
import subprocess
from pathlib import Path

import pytest

from hfjobs import launch

BUCKET = "hf://buckets/someone/runs"


def test_grpo_smoke_dry_run_prints_two_timed_jobs_and_submits_nothing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("submitted on a dry run"))
    code = launch.main(
        ["grpo-smoke", "--dataset", "hf://datasets/someone/eps", "--hours", "1", "--bucket", BUCKET]
    )
    out = capsys.readouterr().out.splitlines()
    assert code == 0
    vllm, trainer = (shlex.split(line) for line in out[:2])
    for cmd in (vllm, trainer):
        assert cmd[:3] == ["hf", "jobs", "run"]
        assert cmd[cmd.index("--timeout") + 1] == "60m"
        assert cmd[cmd.index("--flavor") + 1] == "rtx-pro-6000"
    assert "--tool-call-parser" in vllm and "--weight-transfer-config" in vllm
    assert vllm[vllm.index("--network-group") + 1] == trainer[trainer.index("--network-group") + 1]
    assert "grpo/train_memory_grpo.py" in trainer[-1]
    assert "estimate: $5.50" in out[2]


def test_submit_refused_by_the_guard_submits_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch.budget, "guard", lambda *a, **k: False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("submitted past the guard"))
    argv = ["sft", "--config", "x.yaml", "--hours", "3", "--bucket", BUCKET, "--submit"]
    argv += ["--data", f"{BUCKET}/data/sft"]
    assert launch.main(argv) == 1


def test_estimate_and_timeout() -> None:
    assert launch.estimate("h200", 2, 2) == 20.0
    assert launch.timeout_for(0.25) == "15m"


def test_judge_key_goes_to_the_trainer_only(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["grpo-smoke", "--dataset", "hf://datasets/someone/eps", "--hours", "1"]
    launch.main([*argv, "--bucket", BUCKET, "--judge-key", "OPENROUTER_API_KEY"])
    vllm, trainer = (shlex.split(line) for line in capsys.readouterr().out.splitlines()[:2])
    assert "OPENROUTER_API_KEY" in trainer and "OPENROUTER_API_KEY" not in vllm


def test_code_dir_goes_to_the_trainer(capsys: pytest.CaptureFixture[str], tmp_path) -> None:
    argv = ["grpo-smoke", "--dataset", "hf://datasets/someone/eps", "--hours", "1"]
    launch.main([*argv, "--bucket", BUCKET, "--code-dir", str(tmp_path)])
    vllm, trainer = (shlex.split(line) for line in capsys.readouterr().out.splitlines()[:2])
    assert f"{tmp_path}:{launch.CODE_MOUNT}:ro" in trainer
    assert "--attn_implementation=sdpa" in trainer[-1]  # rtx-pro-6000 is the default flavor
    assert not any("=" in a for i, a in enumerate(trainer) if trainer[i - 1] == "--secrets")


def test_resume_and_max_steps_go_to_the_trainer_only(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["grpo-smoke", "--dataset", "hf://datasets/someone/eps", "--hours", "1"]
    ckpt = f"{launch.OUT_MOUNT}/run-a/checkpoint-5"
    launch.main([*argv, "--bucket", BUCKET, "--resume", ckpt, "--max-steps", "7"])
    vllm, trainer = (shlex.split(line) for line in capsys.readouterr().out.splitlines()[:2])
    assert f"--resume_from_checkpoint={ckpt}" in trainer[-1] and "--max_steps=7" in trainer[-1]
    assert "resume_from_checkpoint" not in " ".join(vllm)


def test_no_resume_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["grpo-smoke", "--dataset", "hf://datasets/someone/eps", "--hours", "1"]
    launch.main([*argv, "--bucket", BUCKET])
    trainer = shlex.split(capsys.readouterr().out.splitlines()[1])
    assert "resume_from_checkpoint" not in trainer[-1] and "max_steps" not in trainer[-1]


def test_job_id_reads_the_owner_and_id_from_hf_output() -> None:
    out = "id=abc123 name=x-trainer url=https://huggingface.co/jobs/someone/6b1336a05f905d98005759ab\n"
    assert launch.job_id(out) == "someone/6b1336a05f905d98005759ab"
    assert launch.job_id("no job here") is None


def _fake_hf(tmp_path, stages: list[str]):
    """An `hf` CLI that reports `stages` in turn ("FAIL" = the status read itself fails)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "stages").write_text("\n".join(stages) + "\n")
    hf = bin_dir / "hf"
    hf.write_text(
        "#!/bin/bash\n"
        f"S={tmp_path}/stages; C={tmp_path}/cancels\n"
        'case "$1 $2" in\n'
        ' "jobs inspect") s=$(head -1 $S); [ $(wc -l < $S) -gt 1 ] && sed -i.b 1d $S;\n'
        '   [ "$s" = FAIL ] && exit 1; echo "{\\"status\\":{\\"stage\\":\\"$s\\"}}";;\n'
        ' "jobs cancel") echo "$3" >> $C;;\n'
        ' "jobs logs") echo "step 1";;\n'
        "esac\n"
    )
    hf.chmod(0o755)
    return bin_dir


def _watch(tmp_path, stages, *jobs):
    import os
    import subprocess
    from pathlib import Path

    bin_dir = _fake_hf(tmp_path, stages)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "WATCH_START_LIMIT": "0",
        "WATCH_POLL": "0.05",
    }
    script = Path(__file__).resolve().parents[1] / "hfjobs" / "watch.sh"
    out = subprocess.run(
        [str(script), "me", *jobs], env=env, capture_output=True, text=True, timeout=30
    )
    cancels = tmp_path / "cancels"
    return out, cancels.read_text().split() if cancels.exists() else []


def test_a_failed_status_read_never_cancels_a_running_job(tmp_path) -> None:
    out, cancels = _watch(tmp_path, ["RUNNING", "FAIL", "FAIL", "COMPLETED"], "t1")
    assert out.returncode == 0 and cancels == []


def test_a_job_that_never_starts_is_cancelled(tmp_path) -> None:
    out, cancels = _watch(tmp_path, ["QUEUED", "QUEUED"], "t1", "v1")
    assert out.returncode == 1 and cancels == ["me/t1", "me/v1"]


def test_sft_resumes_from_a_checkpoint(capsys: pytest.CaptureFixture[str]) -> None:
    from hfjobs import launch

    launch.main(
        [
            "sft",
            "--hours",
            "1",
            "--bucket",
            "hf://buckets/u/b",
            "--config",
            "sft/x.yaml",
            "--resume",
            "/outputs/memsft-x/checkpoint-25",
            "--data",
            "hf://buckets/u/b/data/sft",
        ]
    )
    assert "--resume_from_checkpoint=/outputs/memsft-x/checkpoint-25" in capsys.readouterr().out


GRPO = ["--dataset", "hf://datasets/someone/eps", "--hours", "1", "--bucket", BUCKET]


@pytest.mark.parametrize("name", ["grpo", "grpo-smoke"])
def test_grpo_and_its_old_alias_print_the_same_two_jobs(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert launch.main([name, *GRPO]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) >= 3 and "estimate: $5.50" in out[2]


def test_vllm_window_is_capped_as_on_modal(capsys: pytest.CaptureFixture[str]) -> None:
    launch.main(["grpo", *GRPO])
    vllm = shlex.split(capsys.readouterr().out.splitlines()[0])
    assert vllm[vllm.index("--max-model-len") + 1] == "32768" == str(launch.GRPO_MAX_LEN)


def test_model_in_the_bucket_is_served_and_trained_from(capsys: pytest.CaptureFixture[str]) -> None:
    model = "/outputs/sft-v3/merged"
    launch.main(["grpo", *GRPO, "--model", model, "--flavor", "h200", "--max-steps", "10"])
    vllm, trainer = (shlex.split(line) for line in capsys.readouterr().out.splitlines()[:2])
    assert vllm[vllm.index("serve") + 1] == model
    assert f"{BUCKET}:{launch.OUT_MOUNT}:ro" in vllm  # vLLM can read the merged weights
    assert f"--model_name_or_path={model}" in trainer[-1]
    assert "--max_steps=10" in trainer[-1]
    assert vllm[vllm.index("--flavor") + 1] == trainer[trainer.index("--flavor") + 1] == "h200"


def test_hub_model_needs_no_bucket_on_vllm(capsys: pytest.CaptureFixture[str]) -> None:
    launch.main(["grpo", *GRPO])
    vllm, trainer = (shlex.split(line) for line in capsys.readouterr().out.splitlines()[:2])
    assert vllm[vllm.index("serve") + 1] == launch.MODEL
    assert not any(a.startswith(BUCKET) for a in vllm)
    assert f"--model_name_or_path={launch.MODEL}" in trainer[-1]


def test_sft_mounts_its_data_where_the_configs_read_it(capsys: pytest.CaptureFixture[str]) -> None:
    data = f"{BUCKET}/data/sft"
    launch.main(["sft", "--flavor", "h200", "--hours", "1", "--bucket", BUCKET,
                 "--config", "sft/x.yaml", "--data", data])  # fmt: skip
    out = capsys.readouterr().out.splitlines()
    cmd = shlex.split(out[0])
    assert f"{data}:{launch.SFT_DATA_MOUNT}:ro" in cmd
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    assert "halo launch sft" in cmd[-1] and "sdpa" not in cmd[-1]
    assert "estimate: $5.00" in out[1]


def test_sft_without_data_is_refused() -> None:
    with pytest.raises(SystemExit):
        launch.main(["sft", "--hours", "1", "--bucket", BUCKET, "--config", "sft/x.yaml"])


def test_sft_configs_read_from_the_data_mount() -> None:
    from pathlib import Path

    import yaml

    for cfg in (Path(launch.AGENT_DIR) / "sft").glob("sft-memory*.yaml"):
        paths = yaml.safe_load(cfg.read_text())["dataset"]
        assert all(p.startswith(launch.SFT_DATA_MOUNT + "/") for p in paths), cfg


def test_eval_runs_seeds_then_samples(capsys: pytest.CaptureFixture[str]) -> None:
    code = launch.main(
        ["eval", "--flavor", "h200", "--hours", "1", "--bucket", BUCKET, "--model", "someone/m",
         "--label", "x", "--data", f"{BUCKET}/d", "--files", "dev.jsonl", "--seeds", "0", "1",
         "--sample-files", "train.jsonl", "--samples", "2", "--lookup", "v2", "--prompt", "v3", "--regress"]
    )  # fmt: skip
    inner = shlex.split(capsys.readouterr().out.split("\nestimate:")[0])[-1]
    assert code == 0 and "pip install -q 'model2vec" in inner
    runs = [x for x in inner.split("&&") if "eval.py" in x]
    assert len(runs) == 4 and all("--lookup v2 --prompt v3" in x for x in runs)
    assert ["--temperature" in x for x in runs] == [False, False, True, True]
    assert "/dev-s1 --resume" in runs[1] and "/train-t2 --resume" in runs[3]
    assert "import pyarrow" in inner and "--skills ifeval,gsm8k,mmlu,bfcl" in inner
    assert "guardrails.regress run" in inner and inner.index("/train-t2") < inner.index(
        "regress run"
    )


def test_sft_keeps_its_dataset_cache_off_the_bucket_mount() -> None:
    import inspect

    from hfjobs import launch

    source = inspect.getsource(launch.sft_command)
    assert "HF_DATASETS_CACHE=/tmp/" in source and "HALO_DATASET_NUM_PROC=1" in source


def test_every_training_config_is_valid_yaml():
    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    configs = [*root.glob("grpo/*.yaml"), *root.glob("sft/*.yaml")]
    assert configs
    for f in configs:
        assert yaml.safe_load(f.read_text(encoding="utf-8"))["model_name_or_path"], f.name


def test_eval_arms_share_one_server_and_run_in_parallel(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["eval", "--hours", "0.5", "--bucket", BUCKET, "--model", "me/base", "--label", "x",
            "--data", "hf://buckets/me/d", "--files", "dev.jsonl", "--seeds", "0", "1",
            "--arms", "a=/outputs/a", "b=/outputs/b"]  # fmt: skip
    assert launch.main(argv) == 0
    inner = shlex.split(capsys.readouterr().out.split("\nestimate:")[0])[-1]
    assert "--max-loras 2" in inner and "--lora-modules a=/outputs/a b=/outputs/b" in inner
    assert inner.count("--model a ") == 2 and inner.count("--model b ") == 2
    assert "/a/dev-s0" in inner and "/b/dev-s1" in inner and "wait $p0 && wait $p1" in inner
    assert subprocess.run(["bash", "-n", "-c", inner]).returncode == 0
