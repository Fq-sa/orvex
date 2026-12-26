import pathlib
import subprocess
import sys
import tempfile

train, qwen = sys.argv[1:]


def run(args, success=True):
    p = subprocess.run(args, capture_output=True, text=True, timeout=60)
    if p.returncode != (0 if success else 1):
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout


with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    checkpoint = root / "model.orvex"
    tiny = [train, "--d-model", "8", "--layers", "1", "--heads", "2",
            "--d-ff", "16", "--seq-len", "4", "--steps", "1", "--rank", "2"]
    for option in (["--unknown"], ["--mode", "bad"], ["--steps", "1x"],
                   ["--heads", "0"], ["--log-every", "0"], ["--lr", "nan"],
                   ["--resume", str(checkpoint)], ["--data", str(root / "missing")],
                   ["--opt", "noop"], ["--mode", "generate"]):
        run(tiny + option, False)
    run(tiny + ["--mode", "cp", "--save", str(checkpoint)])
    run(tiny + ["--mode", "finetune", "--resume", str(checkpoint), "--save", str(checkpoint)])
    after_rl = root / "rl.orvex"
    log = run(tiny + ["--mode", "rl", "--resume", str(checkpoint), "--group-size", "2",
                      "--save", str(after_rl), "--warmup", "0"])
    if "reward=0.0000" in log and after_rl.read_bytes() != checkpoint.read_bytes():
        raise AssertionError("Zero advantage at the frozen reference changed the weights")
    data = root / "bytes.txt"
    data.write_bytes(b"ab" * 20)
    run(tiny + ["--data", str(data), "--save", str(data)], False)
    if data.read_bytes() != b"ab" * 20:
        raise AssertionError("Checkpoint overwrote the training data")
    # A binary alphabet yields different sampled rewards in the same short group.
    data.write_bytes(b"\x00\x01" * 20)
    binary = tiny + ["--data", str(data), "--vocab", "2", "--warmup", "0"]
    before = root / "binary.orvex"
    run(binary + ["--mode", "finetune", "--save", str(before)])
    active = run(binary + ["--mode", "rl", "--group-size", "8", "--resume", str(before),
                           "--save", str(after_rl)])
    if "updates=2" not in active or before.read_bytes() == after_rl.read_bytes():
        raise AssertionError(active)
    if "reward=" not in log or "nan" in log.lower():
        raise AssertionError(log)
    run(tiny + ["--rank", "3", "--resume", str(checkpoint)], False)
    checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
    run(tiny + ["--resume", str(checkpoint)], False)
    run([qwen, "--help"])
    run([qwen, "--model-dir", tmp, "--data-dir", tmp, "--save-lora", str(checkpoint)], False)
