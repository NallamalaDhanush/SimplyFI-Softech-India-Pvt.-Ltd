"""Run with python -m unittest discover -s tests -v."""
import io
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from rag import (RAGIndex, REFUSAL, SYSTEM_PROMPT, answer_question,
                 evidence_prompt, groq_select, load_dataset)

class TestRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RAGIndex(load_dataset(), backend="offline")

    def test_cleaning(self):
        csv = io.BytesIO(b'question,answer\nQ1,A1\nQ1,A2\nQ2,\n,Q3\nQ4,A4\n')
        rows = load_dataset(csv, "sample.csv")
        self.assertEqual(rows.question.tolist(), ["Q1", "Q4"])
        self.assertEqual(rows.answer.tolist(), ["A1", "A4"])

    def test_json(self):
        rows = load_dataset(io.BytesIO(b'[{"question":"Q","answer":"A"}]'), "sample.json")
        self.assertEqual(rows.iloc[0].answer, "A")

    def test_topk(self):
        hits = self.index.retrieve("What are the library opening hours?", 3)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0].source_id, "FAQ-009")
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_prompt(self):
        hits = self.index.retrieve("What is the annual hostel fee?", 2)
        context = json.loads(evidence_prompt("What is the annual hostel fee?", hits))
        self.assertEqual(len(context["retrieved_context"]), 2)
        self.assertIn(REFUSAL, SYSTEM_PROMPT)
        self.assertIn("Answer using only the retrieved context.", SYSTEM_PROMPT)

    def test_mock_groq_integration(self):
        # No network or real API credential: inspect actual SDK call and selected source.
        mock_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"source_id":"FAQ-009"}'))])
        with patch("groq.Groq") as mock_client:
            mock_client.return_value.chat.completions.create.return_value = mock_response
            result = answer_question(self.index, "What are the library opening hours?", mode="groq", api_key="test-key")
            self.assertEqual(result.source.source_id, "FAQ-009")
            call = mock_client.return_value.chat.completions.create.call_args.kwargs
            self.assertEqual(call["messages"][0]["content"], SYSTEM_PROMPT)
            self.assertEqual(len(json.loads(call["messages"][1]["content"])["retrieved_context"]), 3)
            mock_client.assert_called_once()

    def test_invalid_id_refused(self):
        result = answer_question(self.index, "What are the library opening hours?", mode="groq",
                                 selector=lambda *args: "FAQ-999")
        self.assertEqual(result.answer, REFUSAL)
        self.assertIsNone(result.source)

    def test_null_id_refused(self):
        result = answer_question(self.index, "What are the library opening hours?", mode="groq",
                                 selector=lambda *args: None)
        self.assertEqual(result.answer, REFUSAL)

    def test_general_knowledge_refused(self):
        result = answer_question(self.index, "What is the capital of France?")
        self.assertEqual(result.answer, REFUSAL)

    def test_missing_api_key(self):
        result = answer_question(self.index, "What are the library opening hours?", mode="groq")
        self.assertIn("API key", result.status)

    def test_api_error(self):
        def fail(*args):
            raise TimeoutError("secret")
        result = answer_question(self.index, "What are the library opening hours?", mode="groq", selector=fail)
        self.assertEqual(result.answer, REFUSAL)
        self.assertIn("TimeoutError", result.status)
        self.assertNotIn("secret", result.status)

if __name__ == "__main__":
    unittest.main()
