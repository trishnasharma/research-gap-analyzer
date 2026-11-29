from app.extract.quote_check import is_grounded

SOURCE = "We evaluate on LongBench. Our experiments only go up to 32K tokens due to memory limits."


def test_exact_quote_passes():
    assert is_grounded("Our experiments only go up to 32K tokens", SOURCE)


def test_small_whitespace_and_case_differences_pass():
    assert is_grounded("our experiments  only go up to 32k tokens", SOURCE)


def test_invented_quote_fails():
    assert not is_grounded("We scale experiments to one million tokens", SOURCE)
