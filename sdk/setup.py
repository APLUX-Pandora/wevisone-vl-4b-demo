from pathlib import Path
from shutil import copy2, copytree

from setuptools import Distribution, find_packages, setup
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel


class Build(build_py):
    def run(self):
        source = Path(__file__).resolve().parent / "lib"
        library = source / "libwevisone_vl.so"
        runtime = source / "qnn248"
        required = (
            "inventory.json", "manifest.json", "LICENSE.pdf",
            "host/libQnnHtp.so", "host/libQnnSystem.so", "dsp/v73/libQnnHtpV73Skel.so",
        )
        if not library.is_file() or any(not (runtime / name).is_file() for name in required):
            raise RuntimeError("The native library and matching QNN runtime are required")
        with library.open("rb") as stream:
            header = stream.read(20)
        if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != 183:
            raise RuntimeError("The SDK requires a Linux AArch64 library")
        super().run()
        destination = Path(self.build_lib) / "pandora_wevisone_vl_4b" / "_lib"
        destination.mkdir(exist_ok=True)
        copy2(library, destination / library.name)
        copytree(runtime, destination / runtime.name, dirs_exist_ok=True)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class LinuxWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", "linux_aarch64"


setup(
    packages=find_packages("python"),
    package_dir={"": "python"},
    cmdclass={"build_py": Build, "bdist_wheel": LinuxWheel},
    distclass=BinaryDistribution,
)
