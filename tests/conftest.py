import hashlib
import io
import re

import pytest
from reportlab.pdfgen import canvas

from app.store import VectorStore


class FakeEmbedder:
    """Deterministic 16-dim hash embedding: no model download, no network."""

    def embed(self, texts):
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            out.append([b / 255 for b in h[:16]])
        return out


class KeywordEmbedder:
    """Bag-of-words hashed into 4096 dims, L2-normalised: shared words => small cosine distance."""

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 4096  # wide enough that unrelated words rarely collide
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 4096] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


class FakeLLM:
    """Records what it was sent and streams a canned answer."""

    def __init__(self, pieces=("Paris ", "is the capital [1].")):
        self.pieces, self.prompts, self.systems = pieces, [], []

    def stream(self, prompt, system=""):
        self.prompts.append(prompt)
        self.systems.append(system)
        yield from self.pieces


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 14
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "chroma"))
