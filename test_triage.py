import tempfile
import unittest
from pathlib import Path

from triage import DATA, evaluate, read_tickets, suggest, train


class TriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts, labels = read_tickets(DATA / "train.csv")
        cls.model = train(cls.texts, labels)

    def test_bill(self):
        route, ranking = suggest(self.model, "I was charged twice", 0.43)
        self.assertEqual(route, "billing")
        self.assertAlmostEqual(sum(score for _, score in ranking), 1.0)

    def test_no_vocabulary(self):
        self.assertEqual(suggest(self.model, "lunar eclipse", 0), (None, []))

    def test_threshold(self):
        route, ranking = suggest(self.model, "password reset", 1)
        self.assertIsNone(route)
        self.assertEqual(ranking[0][0], "access")

    def test_disjoint_data(self):
        test, _ = read_tickets(DATA / "test.csv")
        self.assertTrue(set(test).isdisjoint(self.texts))

    def test_leakage(self):
        with self.assertRaisesRegex(ValueError, "training ticket"):
            evaluate(self.model, self.texts, [self.texts[0].upper()], ["access"], 0)

    def test_missing_field(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.csv"
            path.write_text("label,text\naccess,\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                read_tickets(path)
