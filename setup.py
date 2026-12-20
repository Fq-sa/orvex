import os
import platform
import shutil
import subprocess
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py

class CMakeBuildPy(build_py):
    def run(self):
        root = Path(__file__).resolve().parent
        build_dir = root / "build"
        cmake = shutil.which("cmake")
        if cmake and (root / "CMakeLists.txt").exists():
            subprocess.run([cmake, "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"], check=True)
            subprocess.run([cmake, "--build", str(build_dir), "--target", "orvex", "-j"], check=True)
            lib_name = "liborvex.dylib" if platform.system() == "Darwin" else "liborvex.so"
            src_lib = build_dir / lib_name
            if src_lib.exists():
                dst_dir = Path(self.build_lib) / "orvex"
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_lib, dst_dir / lib_name)
                pkg_dir = root / "python" / "orvex"
                shutil.copy2(src_lib, pkg_dir / lib_name)
        super().run()

setup(
    cmdclass={"build_py": CMakeBuildPy},
    package_data={"orvex": ["liborvex.dylib", "liborvex.so"]},
    include_package_data=True,
)
