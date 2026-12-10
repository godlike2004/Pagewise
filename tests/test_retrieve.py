from conftest import KeywordEmbedder, make_pdf

from app.config import IngestSettings
from app.ingest import ingest_pdf
from app.models import Chunk, Hit
from app.retrieve import Retriever, build_prompt, to_sources

CFG = IngestSettings(chunk_size=300, chunk_overlap=30)
PAGES = [
    "Cats are small carnivorous mammals that sleep many hours every day.",
    "Rockets burn propellant to produce thrust and reach orbit around the planet.",
    "Bread dough needs flour water yeast and a long slow fermentation.",
]


def indexed(store):
    ingest_pdf(make_pdf(PAGES), "mix.pdf", CFG, KeywordEmbedder(), store)
    return store


def test_best_page_ranks_first_and_distances_ascend(store):
    r = Retriever(indexed(store), KeywordEmbedder(), top_k=3, max_distance=2.0)
    hits = r.retrieve("how do rockets reach orbit with thrust?")
    assert hits[0].chunk.page == 2
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_top_k_is_respected(store):
    r = Retriever(indexed(store), KeywordEmbedder(), top_k=2, max_distance=2.0)
    assert len(r.retrieve("anything about flour or cats")) == 2


def test_cutoff_drops_irrelevant_chunks(store):
    r = Retriever(indexed(store), KeywordEmbedder(), top_k=3, max_distance=0.74)
    assert r.retrieve("zebra quantum xylophone") == []


def test_empty_index_returns_nothing(store):
    assert Retriever(store, KeywordEmbedder(), 5, 0.74).retrieve("hello") == []


def test_sources_are_numbered_and_snippets_truncated():
    chunk = Chunk(chunk_id="c1", doc_id="d", filename="f.pdf", page=7, text="x" * 500)
    src = to_sources([Hit(chunk=chunk, distance=0.123456)])[0]
    assert (src.n, src.filename, src.page, src.distance) == (1, "f.pdf", 7, 0.1235)
    assert len(src.snippet) == 300


def test_prompt_numbers_sources_to_match_citations():
    mk = lambda i: Hit(  # noqa: E731
        chunk=Chunk(chunk_id=f"c{i}", doc_id="d", filename="f.pdf", page=i, text=f"text {i}"),
        distance=0.1,
    )
    prompt = build_prompt("why?", [mk(4), mk(9)])
    assert '<source id="1" file="f.pdf" page="4">' in prompt
    assert '<source id="2" file="f.pdf" page="9">' in prompt
    assert prompt.endswith("Question: why?")
