"""Run with: python tests/test_app.py"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_recommendations_show():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.selectbox[0].select("Pune").run()
    app.button[0].click().run()
    assert not app.exception
    assert any("[1]" in m.value for m in app.markdown)


def test_assistant_asks_for_a_city():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.text_input[1].input("2 BHK under 80 lakh")
    app.button[1].click().run()
    assert not app.exception
    assert any("name a location" in m.value for m in app.markdown)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")