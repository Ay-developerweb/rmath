from importlib.metadata import version

import rmath


def test_version_matches_package_metadata():
    assert rmath.__version__ == version("rmath-py")
