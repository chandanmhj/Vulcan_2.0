from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositorySmoke(unittest.TestCase):
    def test_document_heads(self):
        from html.parser import HTMLParser

        class Head(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag == "meta":
                    attributes = dict(attrs)
                    keys.append(attributes.get("name") or attributes.get("property"))
                elif tag == "title":
                    keys.append(tag)

        for path in ['frontend/index.html', 'frontend/app.html', 'frontend/flow.html']:
            with self.subTest(path=path):
                keys = []
                source = (ROOT / path).read_text(encoding="utf8")
                Head().feed(source.split("</head>")[0])
                required = ['title', 'robots'] if path == 'raw_design.html' else ['title', 'description', 'og:title', 'og:description']
                for key in required:
                    self.assertEqual(keys.count(key), 1, key)

    def test_python_sources_compile(self):
        for relative in (
            'src/__init__.py',
            'src/api/__init__.py',
            'src/api/compute_bands.py',
            'src/api/evidence_builder.py',
            'src/api/llm_explainer.py',
            'src/api/sensitivity_taxonomy.py',
            'src/api/server.py',
            'src/data_generation/__init__.py',
            'src/data_generation/entities.py',
            'src/data_generation/fraud_injection.py',
            'src/data_generation/generate_dataset.py',
            'src/data_generation/text_generation.py',
            'src/data_generation/transactions.py',
            'src/evaluation/__init__.py',
            'src/evaluation/check_difficulty_breakdown.py',
            'src/evaluation/cost_weighted_evaluation.py',
            'src/evaluation/generate_ablation_chart.py',
            'src/explainability/__init__.py',
            'src/explainability/train_explanation_head.py',
            'src/explainability/treeshap_oracle.py',
            'src/explainability/validate_explanation_fidelity.py',
            'src/models/__init__.py',
            'src/models/architecture.py',
            'src/models/dataset.py',
            'src/models/feature_list.py',
            'src/models/tokenizer.py',
            'src/models/train.py',
            'tests/__init__.py',
            'tests/test_sanitization.py',
        ):
            with self.subTest(path=relative):
                compile((ROOT / relative).read_bytes(), relative, "exec")


if __name__ == "__main__":
    unittest.main()
