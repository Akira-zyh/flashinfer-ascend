"""Build, install, and smoke-test a complete wheel on its physical SoC."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time


PREFLIGHT = """
import sys
import torch
import torch_npu
from flashinfer.runtime import current_hardware

available, count = torch.npu.is_available(), torch.npu.device_count()
print(available, count, flush=True)
assert available and count > 0, "release smoke requires a visible NPU"
torch.npu.set_device(0)
print(torch.npu.get_device_name(0), current_hardware(), flush=True)
assert current_hardware().soc_model == sys.argv[1], "wheel target differs from the local device"
assert (torch.ones(8, device="npu") + 1).sum().item() == 16
"""

VERIFY_INSTALL = """
import json
from pathlib import Path
import sys

import flashinfer
from flashinfer.aclnn._native import verified_adapter
from flashinfer._resources import data_root

module = Path(flashinfer.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix).resolve()), module
metadata = json.loads((data_root() / "wheel.json").read_text())
assert metadata == json.loads(sys.argv[1]), metadata
verified_adapter()
print(module, flush=True)
print(json.dumps(metadata, sort_keys=True), flush=True)
"""


def main(argv=None):
    from flashinfer._wheel import canonical_target, distribution_name, family_socs
    from flashinfer.runtime.targets import canonical_soc_model
    from tests.production_inventory import native_kernel_ids

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc", required=True, help="physical SoC: A2, A3, A5, or the canonical name")
    parser.add_argument("--log-dir", type=Path, required=True, help="a new directory for logs and the wheel")
    parser.add_argument("--cache-dir", type=Path, help="reuse this AOT cache to measure a warm build")
    args = parser.parse_args(argv)
    aliases = {"a2": "Ascend910B", "a3": "Ascend910C", "a5": "Ascend950"}
    try:
        soc = canonical_soc_model(aliases.get(args.soc.lower(), args.soc))
        family = canonical_target(soc)
    except ValueError as error:
        parser.error(str(error))

    root = Path(__file__).resolve().parents[1]
    logs = args.log_dir.resolve()
    logs.mkdir(parents=True, exist_ok=False)
    cache = (args.cache_dir or logs / "aot-cache").resolve()
    temporary = logs / "tmp"
    temporary.mkdir(mode=0o700)
    environment = dict(os.environ, FLASHINFER_AOT_CACHE_DIR=str(cache), TMPDIR=str(temporary))
    for name in ("FLASHINFER_AOT_CONFIG", "FLASHINFER_AOT_PREBUILT", "FLASHINFER_AOT_SOCS",
                 "ASCEND_CUSTOM_OPP_PATH", "FLASHINFER_AOT_PATHS", "FLASHINFER_ACLNN_ADAPTER_PATH"):
        environment.pop(name, None)
    environment["FLASHINFER_AOT_ALL"] = "1"
    installed_env = dict(environment, FLASHINFER_NPU_JIT_DISABLE="1")
    installed_env.pop("PYTHONPATH", None)
    installed_env.pop("PYTHONHOME", None)
    steps = []
    summary = dict(soc=soc, wheel_family=family, aot_cache=str(cache), temp_dir=str(temporary), steps=steps)
    started = time.monotonic()

    def run(name, command, *, cwd=root, env=environment):
        command = list(map(str, command))
        step_start = time.monotonic()
        log = logs / (name + ".log")
        with log.open("w") as output:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT)
        record = dict(stage=name, elapsed_seconds=round(time.monotonic() - step_start, 3),
                      exit_code=result.returncode, command=command, cwd=str(cwd), log=log.name)
        steps.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
        result.check_returncode()

    status = 1
    try:
        run("preflight", [sys.executable, "-B", "-c", PREFLIGHT, soc])
        wheel_dir = logs / "wheels"
        run("build", [sys.executable, "-B", "-m", "flashinfer.aot.wheels",
                      "--soc", soc, "--output-dir", wheel_dir])
        distribution = distribution_name(family)
        wheels = list(wheel_dir.glob(distribution + "-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("expected exactly one " + distribution + " wheel")
        wheel = wheels[0]
        summary["wheel"] = str(wheel.relative_to(logs))
        summary["sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()

        venv = logs / "venv"
        installed = logs / "installed"
        installed.mkdir()
        python = venv / "bin/python"
        run("venv", [sys.executable, "-B", "-m", "venv", venv])
        run("install", [python, "-I", "-B", "-m", "pip", "install", "--no-index",
                        "--no-deps", "--force-reinstall", wheel], cwd=installed, env=installed_env)
        sdk = importlib.util.find_spec("acl")
        if sdk is None or not sdk.origin:
            raise RuntimeError("CANN Python ACL is missing from the release smoke environment")
        site = venv / ("lib/python%d.%d/site-packages" % sys.version_info[:2])
        paths = dict.fromkeys((sysconfig.get_path("purelib"), sysconfig.get_path("platlib"),
                               str(Path(sdk.origin).resolve().parent)))
        (site / "_deps.pth").write_text("".join(path + "\n" for path in paths))
        metadata = dict(schema_version=2, family=family, distribution=distribution,
                        soc_models=list(family_socs(family)),
                        kernel_ids=sorted(native_kernel_ids(*family_socs(family))))
        run("verify-install", [python, "-I", "-B", "-c", VERIFY_INSTALL, json.dumps(metadata)],
            cwd=installed, env=installed_env)
        run("selftest", [python, "-I", "-B", "-m", "flashinfer", "selftest"],
            cwd=installed, env=installed_env)
        status = 0
    except subprocess.CalledProcessError as error:
        status = 128 - error.returncode if error.returncode < 0 else error.returncode
    except (OSError, RuntimeError) as error:
        summary["error"] = str(error)
        print(str(error), file=sys.stderr, flush=True)
    finally:
        summary.update(exit_code=status, elapsed_seconds=round(time.monotonic() - started, 3))
        (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
