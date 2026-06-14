import isic2018


def test_version_is_str() -> None:
    assert isinstance(isic2018.__version__, str)
