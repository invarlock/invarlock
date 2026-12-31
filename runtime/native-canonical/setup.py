"""Build a separate binary distribution. A failed compile always aborts the build."""

import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildEncoder(build_ext):
    def build_extensions(self):
        if (
            sys.implementation.name != "cpython"
            or sys.version_info[:2] not in ((3, 12), (3, 13))
            or sysconfig.get_config_var("Py_GIL_DISABLED")
            or sys.platform not in ("darwin", "linux")
        ):
            raise RuntimeError(
                "Requires CPython 3.12 or 3.13 with the GIL on macOS or Linux"
            )
        super().build_extensions()


setup(
    cmdclass={"build_ext": BuildEncoder},
    ext_modules=[Extension("_invarlock_canonical", ["_invarlock_canonical.c"])],
)
