import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.multimodal_rag import MultimodalRAG, build_sample_rag, tokenize  # noqa: E402


class TestIndexing(unittest.TestCase):
    def test_sample_corpus_has_all_modalities(self):
        rag = build_sample_rag()
        counts = rag.modality_counts()
        self.assertEqual(counts, {"text": 3, "image": 3, "table": 3})

    def test_table_row_becomes_searchable_text(self):
        rag = MultimodalRAG()
        item = rag.add_table_row(
            "row-1", {"model": "Widget", "watts": "450"}, source="sheet.csv")
        self.assertEqual(item.modality, "table")
        self.assertIn("model: Widget", item.content)
        self.assertIn("watts: 450", item.content)

    def test_tokenize_lowercases_and_keeps_numbers(self):
        self.assertEqual(tokenize("SunMax 450 Watts!"), ["sunmax", "450", "watts"])


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.rag = build_sample_rag()

    def test_table_row_found_by_cell_value(self):
        results = self.rag.search("Which panel has 450 watts?", top_k=1)
        self.assertEqual(results[0]["id"], "table-panel-450")
        self.assertEqual(results[0]["modality"], "table")

    def test_image_caption_found_by_visual_description(self):
        results = self.rag.search("photo of panels on a house roof", top_k=2)
        self.assertTrue(any(r["modality"] == "image" for r in results))
        self.assertEqual(results[0]["id"], "img-roof-install")

    def test_text_chunk_found_for_maintenance(self):
        results = self.rag.search("clean panels dust efficiency", top_k=1)
        self.assertEqual(results[0]["id"], "text-maintenance")
        self.assertEqual(results[0]["modality"], "text")

    def test_modality_filter_restricts_results(self):
        results = self.rag.search("solar panel price watts", top_k=3,
                                  modality="table")
        self.assertTrue(results)
        self.assertTrue(all(r["modality"] == "table" for r in results))

    def test_invalid_modality_rejected(self):
        with self.assertRaises(ValueError):
            self.rag.search("solar", modality="audio")

    def test_empty_query_returns_no_results(self):
        self.assertEqual(self.rag.search(""), [])
        self.assertEqual(self.rag.search("   "), [])


class TestAnswers(unittest.TestCase):
    def setUp(self):
        self.rag = build_sample_rag()

    def test_answer_synthesises_with_citations_and_modality(self):
        reply = self.rag.answer("What is the price of the 450 watts panel?")
        self.assertIn("table-panel-450", reply["answer"])
        self.assertIn("(table)", reply["answer"])
        self.assertTrue(reply["citations"])
        self.assertIn("[table-panel-450 | table | panels.csv row 2]",
                      reply["citations"])

    def test_answer_can_mix_modalities(self):
        reply = self.rag.answer("solar panel roof photo price watts", top_k=4)
        modalities = {r["modality"] for r in reply["results"]}
        self.assertGreaterEqual(len(modalities), 2)

    def test_unknown_question_gets_no_evidence_message(self):
        reply = self.rag.answer("quantum telescope nebula galaxy")
        self.assertEqual(reply["citations"], [])
        self.assertIn("could not find", reply["answer"])


if __name__ == "__main__":
    unittest.main()
