import io

from PIL import Image

from rag.answer import NOT_FOUND, blocks, parse, request_body, without_label

FIGURE = {"figure_id": "70-1", "kind": "picture", "title": "Approvals:", "caption": "By year",
          "x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.8}
PAGES = [{"page_id": 70, "title": "Deck A", "page_number": 8, "text": "", "figures": [FIGURE]},
         {"page_id": 80, "title": "Deck B", "page_number": 1, "text": "", "figures": []}]


def test_answer_with_a_figure():
    out = blocks({"answered": True, "answer": "It rose.", "pages": [1, 9], "figure": "1a", "explanation": "Bars."},
                 PAGES)
    assert out["blocks"][0] == {"type": "text", "text": "It rose.", "sources": [1]}  # page 9 does not exist
    assert out["blocks"][1] == {"type": "figure", "figure_id": "70-1", "image": "/figures/70-1.jpg",
                                "title": "Approvals: By year", "explanation": "Bars.", "source": 1}
    assert out["sources"][0] == {"number": 1, "page_id": 70, "document": "Deck A", "page": 8,
                                 "image": "/pages/70.jpg"}


def test_made_up_figure_shows_the_page_instead():
    out = blocks({"answered": True, "answer": "Yes.", "pages": [2], "figure": "7Z", "explanation": ""}, PAGES)
    assert out["blocks"][1]["type"] == "page" and out["blocks"][1]["image"] == "/pages/80.jpg"


def test_not_answered_shows_no_figure():
    out = blocks({"answered": False, "answer": "Maybe 5.", "pages": [1], "figure": "1A", "explanation": ""}, PAGES)
    assert not out["answered"] and [b["text"] for b in out["blocks"]] == [NOT_FOUND]
    assert not blocks({}, PAGES)["answered"]


def test_broken_replies_are_survivable():
    assert parse('{"answered": true, "answer": "It ro')["answer"] == "It ro"
    assert parse("Plain words")["answer"] == "Plain words"
    assert parse('{"answered": tr')["answer"] == ""
    assert blocks({"answer": "Yes.", "pages": "1", "figure": None}, PAGES)["blocks"][0]["sources"] == []


def test_request_puts_the_question_last():
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20)).save(buffer, "JPEG")
    content = request_body("Did it rise?", PAGES, lambda page_id: buffer.getvalue())["messages"][1]["content"]
    assert [c["type"] for c in content] == ["text", "image_url", "text", "image_url", "text"]
    assert content[0]["text"] == "Page 1, from Deck A. Figures: 1A (picture, center middle: By year)"
    assert content[-1]["text"] == "Question: Did it rise?"


def test_labels_are_not_shown_to_readers():
    assert without_label("Figure 1A on page 1 shows it. See 1a.", "1A", "table") == "This table shows it. See this table."
    assert without_label("Bars rise, as the chart 2B shows.", "2B", "picture") == "Bars rise, as this chart shows."
    assert without_label("11A and 1AB stay.", "1A", "picture") == "11A and 1AB stay."
