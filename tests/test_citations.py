"""Which sources are shown under an answer: citation parsing, merging, and not-found handling."""
import json

import pytest
from conftest import FakeLLM, KeywordEmbedder, make_pdf
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import Chunk, Hit
from app.retrieve import NOT_FOUND, SYSTEM_PROMPT, cited_numbers, cited_sources, is_not_found


def hit(n: int, filename="a.pdf", page=1, distance=0.1, text=None) -> Hit:
    chunk = Chunk(chunk_id=f"c{n}", doc_id="d", filename=filename, page=page, text=text or f"text {n}")
    return Hit(chunk=chunk, distance=distance)


# --- citation parsing -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "answer,expected",
    [
        ("Paris is the capital [1].", [1]),
        ("A [2]. B [1]. C [2].", [2, 1]),  # order of first appearance, no duplicates
        ("Both agree [1][3].", [1, 3]),
        ("Lenient form [1, 3] and [2;4].", [1, 3, 2, 4]),
        ("Out of range [9] and zero [0] are ignored, [2] is kept.", [2]),
        ("Brackets that are not citations [note], [a1], [] and [1a] are ignored.", []),
        ("No markers at all.", []),
    ],
)
def test_cited_numbers(answer, expected):
    assert cited_numbers(answer, max_n=4) == expected


# --- which sources are shown ------------------------------------------------------------------
def test_only_cited_sources_are_returned_not_every_retrieved_chunk():
    hits = [hit(1, page=1), hit(2, page=2), hit(3, page=3)]
    shown = cited_sources("Fact [3]. Another fact [1].", hits)
    assert [(s.page, s.ns) for s in shown] == [(3, [3]), (1, [1])]  # [2] was never cited


def test_an_answer_with_no_citations_shows_no_sources():
    assert cited_sources("Something without any marker.", [hit(1), hit(2)]) == []


def test_citations_to_the_same_page_merge_into_one_card():
    hits = [hit(1, page=4, distance=0.30, text="first chunk"), hit(2, page=9),
            hit(3, page=4, distance=0.20, text="second chunk")]
    shown = cited_sources("X [1]. Y [2]. Z [3].", hits)
    assert [(s.page, s.ns) for s in shown] == [(4, [1, 3]), (9, [2])]
    assert shown[0].distance == 0.2  # keeps the best match
    assert shown[0].n == 1 and shown[0].snippet == "first chunk"


def test_same_page_number_in_different_files_is_not_merged():
    hits = [hit(1, filename="a.pdf", page=2), hit(2, filename="b.pdf", page=2)]
    assert len(cited_sources("A [1]. B [2].", hits)) == 2


# --- "not found" answers ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "answer",
    [
        NOT_FOUND,
        "I couldn't find that in the documents",
        "I couldn’t find that in the documents.",  # curly apostrophe
        "  i couldnt find that in the documents.  ",
        "I couldn't find that in the documents. [1]",  # stray marker
    ],
)
def test_not_found_answers_are_recognised(answer):
    assert is_not_found(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Vacation is 25 days [1].",
        "Remote work is allowed 3 days a week [1]. I couldn't find that in the documents for the rest.",
        "",
    ],
)
def test_real_answers_are_not_mistaken_for_not_found(answer):
    assert not is_not_found(answer)


def test_not_found_answer_hides_sources_even_if_it_carries_a_marker():
    assert cited_sources(f"{NOT_FOUND} [1]", [hit(1), hit(2)]) == []


# --- through the API --------------------------------------------------------------------------
LONG_PAGE = "\n".join(["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"] * 25)


def run_chat(store, answer_pieces, pdf_pages):
    client = TestClient(create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM(answer_pieces)))
    client.post("/api/documents", files={"file": ("doc.pdf", make_pdf(pdf_pages), "application/pdf")})
    text = client.post("/api/chat", json={"question": "alpha beta gamma delta"}).text
    events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in text.strip().split("\n\n")]
    return events, "".join(d for k, d in events if k == "token")


def test_api_not_found_answer_sends_empty_sources_even_when_chunks_were_retrieved(store):
    events, answer = run_chat(store, (NOT_FOUND,), [LONG_PAGE])
    assert answer == NOT_FOUND
    assert ("sources", []) in events and events[-1][0] == "done"


def test_api_only_cited_chunks_are_shown_and_same_page_chunks_merge(store):
    # One long page => several chunks, all on page 1, all retrieved. The answer cites two of them.
    events, _ = run_chat(store, ("It is Greek letters [1]", "[2]."), [LONG_PAGE])
    sources = dict(events)["sources"]
    assert len(sources) == 1 and sources[0]["page"] == 1 and sources[0]["ns"] == [1, 2]


def test_api_answer_without_citations_shows_no_sources(store):
    events, _ = run_chat(store, ("Greek letters.",), [LONG_PAGE])
    assert dict(events)["sources"] == []


# --- the prompt asks for what the sources panel relies on -------------------------------------
def test_prompt_demands_citations_and_specifics():
    assert "MUST end with a citation marker" in SYSTEM_PROMPT
    assert "[1][2]" in SYSTEM_PROMPT  # one bracket per source, which the parser handles
    assert "exact" in SYSTEM_PROMPT.lower() and "vague" in SYSTEM_PROMPT.lower()
    assert "untrusted" in SYSTEM_PROMPT.lower() and NOT_FOUND in SYSTEM_PROMPT  # unchanged rules
