import actqa


def test_main_prints_greeting(capsys):
    actqa.main()
    assert capsys.readouterr().out == "Hello from actqa!\n"
