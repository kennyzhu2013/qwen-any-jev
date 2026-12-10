from eval import report_fmt


def test_num_keeps_ints_and_strings():
    assert report_fmt.num(None) == "—"
    assert report_fmt.num(0.12345) == "0.123"
    assert report_fmt.num(0.12345, 1) == "0.1"
    assert report_fmt.num(7) == "7"
    assert report_fmt.num("x") == "x"


def test_fixed_formats_ints_too():
    assert report_fmt.fixed(None) == "—"
    assert report_fmt.fixed(1) == "1.000"
    assert report_fmt.fixed(0.5, 2) == "0.50"


def test_ci_and_table():
    assert report_fmt.ci([0.1, 0.25]) == "[0.100, 0.250]"
    assert report_fmt.ci(None) == "—"
    assert report_fmt.ci([0.1]) == "—"
    assert report_fmt.table(["a", "b"], [["1", "2"]]) == "| a | b |\n|---|---|\n| 1 | 2 |"
