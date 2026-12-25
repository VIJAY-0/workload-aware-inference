from rag.figures import caption_box, choose, in_order, title_box


def item(label, box, score=0.9):
    return {"label": label, "box": box, "score": score}


def test_choose_keeps_whole_figures_only():
    chart, inner = item("picture", (0, 0.2, 1, 0.8)), item("picture", (0.1, 0.3, 0.6, 0.6))
    logo, unsure = item("picture", (0.9, 0, 1, 0.1)), item("table", (0, 0.8, 1, 1), 0.4)
    assert choose([inner, logo, chart, unsure, item("text", (0, 0, 1, 1))]) == [chart]


def test_caption_must_be_near():
    figure = (0.1, 0.2, 0.5, 0.6)
    near, far = item("caption", (0.1, 0.62, 0.5, 0.66)), item("caption", (0.1, 0.9, 0.5, 1))
    beside, axis = item("caption", (0.6, 0.62, 0.9, 0.66)), item("caption", (0.2, 0.55, 0.4, 0.59))
    assert caption_box(figure, [far, near, beside]) == near["box"]
    assert caption_box(figure, [far, beside, axis]) is None


def test_title_falls_back_to_the_highest_heading():
    low, high = item("section_header", (0, 0.5, 1, 0.6)), item("section_header", (0, 0.1, 1, 0.2))
    assert title_box([low, high]) == high["box"]
    assert title_box([low, high, item("title", (0, 0.3, 1, 0.4))]) == (0, 0.3, 1, 0.4)
    assert title_box([]) is None


def test_words_are_joined_in_reading_order():
    def box(x, y):
        return [(x, y), (x + 50, y), (x + 50, y + 30), (x, y + 30)]

    boxes = [box(200, 8), box(0, 60), box(100, 12), box(0, 10)]
    assert in_order(boxes, ["Receipts", "2017", "ANDA", "Monthly"]) == "Monthly ANDA Receipts 2017"
