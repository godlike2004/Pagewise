import pytest
from conftest import make_pdf

from app.config import IngestSettings
from app.ingest import IngestError, chunk_text, extract_pages, ingest_pdf, sanitize_filename

CFG = IngestSettings(chunk_size=200, chunk_overlap=40, max_file_mb=1, max_pages=5)


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, 200, 40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert set(chunks[0].split()[-2:]) & set(chunks[1].split())  # overlap shared


def test_chunk_text_short_and_invalid():
    assert chunk_text("hello", 200, 40) == ["hello"]
    assert chunk_text("   ", 200, 40) == []
    with pytest.raises(ValueError):
        chunk_text("x", 100, 100)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("../../etc/passwd", "passwd.pdf"),
        ("C:\\evil\\report.pdf", "report.pdf"),
        ("my file<>.PDF", "my file__.PDF"),
        ("", "document.pdf"),
        ("सूर्योदय नियमावली.pdf", "सूर्योदय नियमावली.pdf"),
        ("bad\x00name\n.pdf", "bad_name_.pdf"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


def test_rejects_non_pdf_and_too_many_pages():
    with pytest.raises(IngestError):
        extract_pages(b"not a pdf", 5)
    with pytest.raises(IngestError):
        extract_pages(make_pdf([f"page {i}" for i in range(6)]), 5)


def test_ingest_keeps_page_numbers_and_is_idempotent(store, embedder):
    pdf = make_pdf(["Alpha content on page one", "Bravo content on page two"])
    info = ingest_pdf(pdf, "doc.pdf", CFG, embedder, store)
    assert (info.pages, info.chunks) == (2, 2)
    again = ingest_pdf(pdf, "other.pdf", CFG, embedder, store)
    assert again.doc_id == info.doc_id and len(store.list_documents()) == 1
    metas = store._col.get(include=["metadatas"])["metadatas"]
    assert sorted(m["page"] for m in metas) == [1, 2]


def test_delete_document(store, embedder):
    info = ingest_pdf(make_pdf(["hello world"]), "a.pdf", CFG, embedder, store)
    assert store.delete_document(info.doc_id) is True
    assert store.delete_document(info.doc_id) is False
    assert store.list_documents() == []


def test_unmapped_glyphs_use_poppler_when_available(monkeypatch):
    import app.ingest as ing

    class FakePage:
        def extract_text(self):
            return "कम\x00चारी"

    class FakeReader:
        def __init__(self, *_):
            self.pages = [FakePage()]
            self.is_encrypted = False

    monkeypatch.setattr(ing, "PdfReader", FakeReader)
    monkeypatch.setattr(ing, "_poppler_pages", lambda data: ["कर्मचारी\n", ""])
    assert ing.extract_pages(b"%PDF-1.4", 10) == [(1, "कर्मचारी")]
    monkeypatch.setattr(ing, "_poppler_pages", lambda data: None)
    assert ing.extract_pages(b"%PDF-1.4", 10) == [(1, "कमचारी")]
