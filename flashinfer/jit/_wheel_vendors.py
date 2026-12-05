"""Prepare verified wheel vendors before the first FlashInfer device operator."""

from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from threading import RLock

from flashinfer.runtime import SchemaError


_lock = RLock()
_prepared = None


def vendor_temporary_directory(prefix):
    parents = (Path(gettempdir()).resolve(), Path("/tmp"), Path("/var/tmp"))
    error = None
    for parent in dict.fromkeys(parents):
        parent = parent.resolve()
        if "." in str(parent) or os.pathsep in str(parent):
            continue
        try:
            return TemporaryDirectory(prefix=prefix, dir=parent)
        except OSError as failure:
            error = failure
    raise OSError("CANN needs a writable, dot-free temporary directory") from error


def runtime_vendor_directory(match, output_dir):
    relative = Path("packages/vendors") / match.recipe.package_vendor
    vendor = match.directory / relative
    if "." not in str(vendor) and os.pathsep not in str(vendor):
        return vendor
    # CANN may resolve a symlink or /proc fd to the dotted wheel location.
    # Export the entire verified generation to a real dot-free location.
    from flashinfer.aot.build import export_op_package

    output_dir = Path(output_dir).resolve()
    if "." in str(output_dir) or os.pathsep in str(output_dir):
        raise SchemaError("CANN vendor staging requires a dot-free temporary directory")
    return export_op_package(match.directory, output_dir) / relative


@lru_cache(maxsize=1)
def _installed_wheel():
    from flashinfer._resources import data_root, source_root

    if source_root() is not None:
        return None
    root = data_root()
    metadata = root / "wheel.json"
    if metadata.is_file():
        return root, json.loads(metadata.read_text())
    return None


def prepare_wheel_vendors():
    """Register the local wheel's verified vendors in this process."""
    global _prepared
    wheel = _installed_wheel()
    if wheel is None:
        return
    with _lock:
        if _prepared is not None:
            return

        from flashinfer._wheel import distribution_name, family_socs
        from flashinfer.ascendc import _contracts
        from flashinfer.runtime import current_hardware
        from .discovery import AotMissingError, AotPackageIndex

        root, metadata = wheel
        family = metadata.get("family")
        socs = family_socs(family)
        contracts = _contracts()
        if (metadata.get("schema_version") != 2 or metadata.get("soc_models") != list(socs)
                or metadata.get("distribution") != distribution_name(family)
                or metadata.get("kernel_ids") != sorted(contracts)
                or any(spec.target_soc not in socs for _, _, spec in contracts.values())):
            raise SchemaError("wheel metadata does not match the production registry")
        soc = current_hardware().soc_model
        local = tuple((descriptor, spec) for descriptor, _, spec in contracts.values()
                      if spec.target_soc == soc)
        if not local:
            raise SchemaError("wheel contains no production kernel for local SoC " + soc)

        index = AotPackageIndex(roots=(root / "op_packages",))
        temporary = vendor_temporary_directory("flashinfer-wheel-vendors-")
        try:
            vendors = {}
            for descriptor, spec in local:
                try:
                    match = index.find(spec, descriptor=descriptor, target_soc=soc)
                except AotMissingError:
                    # The selected native runner owns its missing/JIT policy.
                    continue
                vendors[match.directory, match.record.fingerprint] = runtime_vendor_directory(
                    match, temporary.name)
            if vendors:
                names = {path.name for path in vendors.values()}
                inherited = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
                paths = [*map(str, vendors.values()),
                         *(path for path in inherited if path and Path(path).name not in names)]
                os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(dict.fromkeys(paths))
        except BaseException:
            temporary.cleanup()
            raise
        # Keep the real vendor directories alive for the CANN process.
        _prepared = temporary, vendors


def prepared_vendor_directory(directory, fingerprint):
    prepared = _prepared
    return None if prepared is None else prepared[1].get((directory, fingerprint))
