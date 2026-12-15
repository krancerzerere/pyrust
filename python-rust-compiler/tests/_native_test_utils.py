import shutil
import subprocess
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def sanitizer_flags() -> list[str]:
    compiler = shutil.which("gcc")
    if compiler is None:
        return []

    with tempfile.TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / "sanitizer_probe.c"
        binary = Path(temp_dir) / "sanitizer_probe"
        source.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        compile_result = subprocess.run(
            [compiler, "-fsanitize=address,undefined", str(source), "-o", str(binary)],
            capture_output=True,
            text=True,
        )
        if compile_result.returncode == 0:
            run_result = subprocess.run([str(binary)], capture_output=True, text=True)
            if run_result.returncode == 0:
                return ["-fsanitize=address,undefined"]

    warnings.warn(
        "Address/undefined-behavior sanitizer runtime is unavailable; "
        "native backend tests will run without sanitizer instrumentation.",
        RuntimeWarning,
        stacklevel=2,
    )
    return []
