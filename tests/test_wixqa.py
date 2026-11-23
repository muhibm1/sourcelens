"""The WixQA adapter and its scoring: conversion, pins, metrics, and the queue-and-record provider."""

import json

from sourcelens import answer as ans
from sourcelens import wixqa
from sourcelens.chunking import chunk
from sourcelens.eval import wixqa as ev

HTML = (
    '<div data-component-type="text"><div>You can refund an order from the dashboard.</div></div>'
    '<div data-component-type="heading"><h2 id="x" level="3">Refunding an order</h2></div>'
    "<div><ol><li>Go to <strong>Orders</strong>.</li><li>Click <strong>Refund</strong>.</li></ol></div>"
    '<div><img src="a.png" /></div>'
    "<table><thead><tr><th>Plan</th><th>Limit</th></tr></thead>"
    "<tbody><tr><td>Basic</td><td>5 GB</td></tr></tbody></table>"
    '<div class="collapsible"><h4 class="collapsible-title">Show me how</h4><div>Open the panel.</div></div>'
)


def test_html_becomes_markdown_with_headings_lists_and_tables():
    md = wixqa.to_markdown(HTML)
    assert "## Refunding an order" in md
    assert "1. Go to Orders." in md and "2. Click Refund." in md
    assert "| Plan | Limit |" in md and "| Basic | 5 GB |" in md
    assert "#### Show me how" in md
    assert "a.png" not in md


def test_corpus_files_chunk_and_map_back_to_article_ids(tmp_path):
    src = tmp_path / "src" / "wix_kb_corpus"
    src.mkdir(parents=True)
    row = {
        "id": "abc123",
        "url": "https://support.wix.com/en/article/refunding-an-order",
        "title": "Refunding an Order",
        "contents": "plain",
        "html_content": HTML,
        "article_type": "article",
    }
    (src / "wix_kb_corpus.jsonl").write_text(json.dumps(row) + "\n")
    m = wixqa.build_corpus(tmp_path / "src", tmp_path / "corpus")
    assert m.files == 1 and m.root == wixqa.ROOT
    index = wixqa.article_index(tmp_path / "corpus")
    path = "content/wix/article/refunding-an-order.md"
    assert index == {path: "abc123"}
    chunks = chunk(path, (tmp_path / "corpus" / path).read_text(), "heading+")
    assert any("Refunding an Order > Refunding an order" in c.heading_path for c in chunks)
    whole = chunk(path, (tmp_path / "corpus" / path).read_text(), "article")
    assert len(whole) == 1 and "5 GB" in whole[0].text


def test_pins_report_missing_and_changed_files(tmp_path):
    bad = wixqa.check_pins(tmp_path)
    assert len(bad) == len(wixqa.FILES) and all("missing" in b for b in bad)
    f = tmp_path / "wixqa_simulated" / "test.jsonl"
    f.parent.mkdir()
    f.write_text("{}\n")
    assert any("differs" in b for b in wixqa.check_pins(tmp_path))


def test_article_recall_counts_needed_articles_in_the_first_k_distinct():
    ranked = ev.distinct(["a", "a", "b", "c", "d", "e", "f"])
    assert ranked == ["a", "b", "c", "d", "e", "f"]
    assert ev.article_recall(ranked, ("a", "f"), 5) == 0.5
    assert ev.article_recall(ranked, ("a", "b"), 5) == 1.0
    assert ev.article_recall(ranked, ("z",), 5) == 0.0


def test_token_f1_ignores_case_markup_and_link_targets():
    assert (
        ev.token_f1("Go to [Orders](https://x.y/z) and click Refund", "go to orders and click refund") == 1.0
    )
    assert ev.token_f1("", "anything") == 0.0
    assert 0 < ev.token_f1("click refund", "go to orders and click refund") < 1


def test_batch_provider_queues_then_serves_the_recorded_reply(tmp_path):
    p = ans.BatchProvider(tmp_path / "r.jsonl", tmp_path / "pending", "some-model")
    c = p.complete("system", "user " + "word " * 600, max_tokens=50)
    assert c.stop_reason == "pending" and p.missing == 1
    (queued,) = (tmp_path / "pending").glob("*.txt")
    assert max(len(line) for line in queued.read_text().splitlines()) <= 1500
    p.record(queued.stem, ' {"ok": true} ')
    assert not queued.exists()
    again = ans.BatchProvider(tmp_path / "r.jsonl", tmp_path / "pending", "some-model")
    c = again.complete("system", "user " + "word " * 600, max_tokens=50)
    assert c.text == '{"ok": true}' and c.cached and again.missing == 0


def test_a_claim_limit_marks_a_quoted_prompt_for_another_corpus():
    rows = [
        {"path": "content/wix/article/a.md", "heading_path": "A", "text": "Click Refund to return the money."}
    ]

    class One:
        model = "m"

        def complete(self, system, user, *, max_tokens):
            claims = [{"text": "Click Refund.", "passage": 1, "quote": "Click Refund to return"}] * 5
            return ans.Completion(json.dumps({"claims": claims}), 0, 0)

    a = ans.answer(One(), "how do I refund?", rows, wixqa.ANSWER_SYSTEM, max_claims=4, refusal=wixqa.REFUSAL)
    assert len(a.claims) == 4 and a.citations == [1] and not a.refused


def test_a_reply_filed_under_the_wrong_prompt_is_refused(tmp_path):
    p = ans.BatchProvider(tmp_path / "r.jsonl", tmp_path / "pending", "m")
    p.complete("sys", "Question: how do I refund an order today please", max_tokens=10)
    p.complete("sys", "Question: where is the domain settings page found", max_tokens=10)
    a, b = sorted((tmp_path / "pending").glob("*.txt"))
    head_a = a.read_text().splitlines()[0].strip("= ")
    assert p.check_reply(a.stem, head_a + '\n{"x": 1}') == '{"x": 1}'
    assert p.check_reply(b.stem, head_a + '\n{"x": 1}') is None
    assert p.check_reply(a.stem, '{"x": 1}') is None
