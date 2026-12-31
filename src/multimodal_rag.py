"""A beginner multimodal RAG pipeline: text + image captions + table rows.

Real knowledge does not live only in paragraphs. It also lives in photos,
charts and spreadsheets. This project puts three modalities into one
searchable index:

- text chunks   (paragraphs from documents)
- image captions (a written description of what an image shows; in a real
  system a vision model writes this caption, here we supply it directly)
- table rows    (one row of a table, turned into searchable text from its
  column names and cell values)

Everything is embedded the same way, with TF-IDF over the words of the
text / caption / cells, so one question can retrieve evidence from any
modality. Every result carries its modality and a citation, and the final
answer synthesises the evidence with citations attached.

Only the Python standard library and NumPy are used. No paid APIs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

MODALITIES = ("text", "image", "table")


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Item:
    """One retrievable piece of evidence, whatever its original modality."""

    id: str
    modality: str          # "text", "image" or "table"
    content: str           # paragraph, caption, or "column: value" row text
    source: str            # where it came from, for citations
    metadata: dict = field(default_factory=dict)

    def citation(self) -> str:
        return f"[{self.id} | {self.modality} | {self.source}]"


# Original sample corpus written for this project: a small solar-panel
# knowledge base spread across the three modalities.
SAMPLE_TEXT_CHUNKS = [
    ("text-solar-basics", "guide.pdf p.1",
     "Solar panels convert sunlight into electricity. A typical rooftop "
     "solar panel produces clean energy during daylight hours and lowers "
     "the monthly electricity bill."),
    ("text-battery", "guide.pdf p.4",
     "A home battery stores extra solar energy from the day so the house "
     "can use stored electricity at night instead of buying from the grid."),
    ("text-maintenance", "guide.pdf p.7",
     "Clean solar panels twice a year with water and a soft brush. Dust "
     "and bird droppings reduce panel efficiency and energy output."),
]

SAMPLE_IMAGE_CAPTIONS = [
    ("img-roof-install", "roof-install.jpg",
     "Photo of blue solar panels mounted in two neat rows on a house roof "
     "under a clear sunny sky, next to a small inverter box."),
    ("img-output-chart", "output-chart.png",
     "Bar chart image showing monthly solar energy output in kilowatt "
     "hours, highest in June and lowest in December."),
    ("img-battery-unit", "battery-unit.jpg",
     "Photo of a white wall-mounted home battery unit with a green "
     "charging indicator light in a garage."),
]

SAMPLE_TABLE_ROWS = [
    ("table-panel-370", "panels.csv row 1",
     {"model": "SunMax 370", "watts": "370", "efficiency": "21 percent",
      "price_usd": "210", "warranty_years": "25"}),
    ("table-panel-450", "panels.csv row 2",
     {"model": "SunMax 450", "watts": "450", "efficiency": "22 percent",
      "price_usd": "285", "warranty_years": "25"}),
    ("table-battery-10", "batteries.csv row 1",
     {"model": "StoreBox 10", "capacity_kwh": "10", "price_usd": "4200",
      "warranty_years": "10"}),
]


class MultimodalRAG:
    """One TF-IDF index over text, image captions and table rows."""

    def __init__(self) -> None:
        self.items: list[Item] = []
        self._vocabulary: dict[str, int] = {}
        self._matrix: np.ndarray | None = None
        self._idf: np.ndarray | None = None

    # -- adding evidence, one method per modality -------------------------
    def add_text(self, id: str, text: str, source: str) -> Item:
        return self._add(Item(id=id, modality="text", content=text, source=source))

    def add_image_caption(self, id: str, caption: str, source: str,
                          image_path: str | None = None) -> Item:
        metadata = {"image_path": image_path or source}
        return self._add(Item(id=id, modality="image", content=caption,
                              source=source, metadata=metadata))

    def add_table_row(self, id: str, row: dict, source: str) -> Item:
        # A row becomes searchable text: "model: SunMax 450, watts: 450, ..."
        content = ", ".join(f"{column}: {value}" for column, value in row.items())
        return self._add(Item(id=id, modality="table", content=content,
                              source=source, metadata={"row": dict(row)}))

    def _add(self, item: Item) -> Item:
        if item.modality not in MODALITIES:
            raise ValueError(f"unknown modality: {item.modality}")
        self.items.append(item)
        self._matrix = None  # rebuild the index lazily on next search
        return item

    # -- the unified embedding --------------------------------------------
    def _build_index(self) -> None:
        token_lists = [tokenize(item.content) for item in self.items]
        vocabulary = sorted({t for tokens in token_lists for t in tokens})
        self._vocabulary = {term: i for i, term in enumerate(vocabulary)}
        document_frequency = Counter()
        for tokens in token_lists:
            document_frequency.update(set(tokens))
        n_docs = len(token_lists)
        self._idf = np.array([
            math.log((1 + n_docs) / (1 + document_frequency[term])) + 1.0
            for term in vocabulary
        ])
        matrix = np.zeros((n_docs, len(vocabulary)))
        for row, tokens in enumerate(token_lists):
            for term, count in Counter(tokens).items():
                matrix[row, self._vocabulary[term]] = 1 + math.log(count)
        matrix = matrix * self._idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = matrix / norms

    def _query_vector(self, query: str) -> np.ndarray:
        vector = np.zeros(len(self._vocabulary))
        for term, count in Counter(tokenize(query)).items():
            if term in self._vocabulary:
                idx = self._vocabulary[term]
                vector[idx] = (1 + math.log(count)) * self._idf[idx]
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    # -- retrieval and answer synthesis ------------------------------------
    def search(self, query: str, top_k: int = 3,
               modality: str | None = None) -> list[dict]:
        """Retrieve evidence from any modality (or one, if filtered)."""
        if modality is not None and modality not in MODALITIES:
            raise ValueError(f"unknown modality: {modality}")
        if not query or not query.strip() or not self.items:
            return []
        if self._matrix is None:
            self._build_index()
        scores = self._matrix @ self._query_vector(query)
        results = []
        for idx in np.argsort(-scores):
            item = self.items[int(idx)]
            if scores[idx] <= 0:
                continue
            if modality is not None and item.modality != modality:
                continue
            results.append({
                "id": item.id,
                "modality": item.modality,
                "content": item.content,
                "source": item.source,
                "citation": item.citation(),
                "score": round(float(scores[idx]), 4),
            })
            if len(results) >= top_k:
                break
        return results

    def answer(self, query: str, top_k: int = 3) -> dict:
        """Synthesise a cited answer from the retrieved evidence."""
        results = self.search(query, top_k=top_k)
        if not results:
            return {
                "answer": "I could not find relevant evidence in the text, "
                          "image captions or tables for that question.",
                "citations": [],
                "results": [],
            }
        lines = [f"Answer based on {len(results)} piece(s) of evidence:"]
        for result in results:
            lines.append(
                f"- ({result['modality']}) {result['content']} {result['citation']}"
            )
        return {
            "answer": "\n".join(lines),
            "citations": [r["citation"] for r in results],
            "results": results,
        }

    def modality_counts(self) -> dict:
        counts = Counter(item.modality for item in self.items)
        return {modality: int(counts.get(modality, 0)) for modality in MODALITIES}


def build_sample_rag() -> MultimodalRAG:
    rag = MultimodalRAG()
    for id_, source, text in SAMPLE_TEXT_CHUNKS:
        rag.add_text(id_, text, source)
    for id_, source, caption in SAMPLE_IMAGE_CAPTIONS:
        rag.add_image_caption(id_, caption, source)
    for id_, source, row in SAMPLE_TABLE_ROWS:
        rag.add_table_row(id_, row, source)
    return rag


if __name__ == "__main__":
    rag = build_sample_rag()
    print("Indexed by modality:", rag.modality_counts())
    for question in [
        "Which solar panel gives 450 watts and what is its price?",
        "What does the roof installation photo show?",
        "How do I clean the panels and keep efficiency high?",
    ]:
        print("\nQ:", question)
        print(rag.answer(question)["answer"])
