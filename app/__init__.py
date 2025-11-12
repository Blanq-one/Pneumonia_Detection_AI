"""
Application package for the Medical Imaging AI project.
"""

from importlib import metadata


def get_version() -> str:
    """
    Return the package version, if available.
    """
    try:
        return metadata.version("medical-imaging-ai")
    except metadata.PackageNotFoundError:
        return "0.1.0-dev"

