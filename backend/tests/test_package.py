from importlib.metadata import version

import rag_forge


def test_backend_package_is_installed_and_importable() -> None:
    assert version("rag-forge")
    assert rag_forge.__name__ == "rag_forge"
