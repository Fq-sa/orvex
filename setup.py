import os
import platform
import shutil
import subprocess
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    _bdist_wheel = None

class CMakeBuildPy(build_py):
    def run(self):
        root = Path(__file__).resolve().parent
        build_dir = root / "build"
        cmake = shutil.which("cmake")
        if not cmake:
            raise RuntimeError("cmake is required to build liborvex from source (install cmake>=3.20 or use a prebuilt wheel)")
        if not (root / "CMakeLists.txt").exists():
            raise RuntimeError("CMakeLists.txt not found in source tree")
        cmake_args = [cmake, "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", "-DORVEX_PORTABLE=ON"]
        if platform.system() == "Darwin":
            deploy = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "14.0")
            cmake_args.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={deploy}")
        subprocess.run(cmake_args, check=True)
        subprocess.run([cmake, "--build", str(build_dir), "--target", "orvex", "-j"], check=True)
        lib_name = "liborvex.dylib" if platform.system() == "Darwin" else "liborvex.so"
        src_lib = build_dir / lib_name
        if not src_lib.exists():
            raise RuntimeError(f"Failed to build native shared library: {src_lib}")
        dst_dir = Path(self.build_lib) / "orvex"
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_lib, dst_dir / lib_name)
        pkg_dir = root / "python" / "orvex"
        shutil.copy2(src_lib, pkg_dir / lib_name)
        super().run()

cmdclass = {"build_py": CMakeBuildPy}
if _bdist_wheel is not None:
    class OrvexBdistWheel(_bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = OrvexBdistWheel

setup(
    cmdclass=cmdclass,
    package_data={"orvex": ["liborvex.dylib", "liborvex.so"]},
    include_package_data=True,
)
