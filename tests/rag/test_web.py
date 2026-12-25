import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from rag.web import Handler


@pytest.fixture
def address():
    store = SimpleNamespace(page_picture={5: b"page"}.get, figure_picture={"5-1": b"figure"}.get)

    class Test(Handler):
        rag = SimpleNamespace(store=store, ask=lambda question: {"question": question})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Test)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def get(url, data=None):
    try:
        with urllib.request.urlopen(url, data) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as problem:
        return problem.code, problem.read()


def test_pictures_come_from_the_database(address):
    assert get(address + "/pages/5.jpg") == (200, b"page")
    assert get(address + "/figures/5-1.jpg") == (200, b"figure")
    for path in ("/pages/6.jpg", "/pages/../rag.db", "/figures/5.jpg", "/rag.db"):
        assert get(address + path)[0] == 404


def test_questions(address):
    assert json.loads(get(address + "/ask", b'{"question": " Why? "}')[1]) == {"question": "Why?"}
    for bad in (b"x", b"{}", b'{"question": ""}', b'{"question": 5}', b"[]"):
        assert get(address + "/ask", bad)[0] == 400
