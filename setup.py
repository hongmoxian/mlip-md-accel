from setuptools import Extension, setup
import sys

prefix = "src/mace_md_lab/fixed_mace/"
extensions = []
if sys.platform.startswith("linux"):
    extensions.append(Extension("mace_md_lab.fixed_mace._neighbors",
                                [prefix + f for f in ("module.c", "coverage.c", "pool.cpp")],
                                language="c++", optional=True))
setup(ext_modules=extensions)
