from __future__ import annotations

import unittest

from exporter import build_word_document


class ExporterTests(unittest.TestCase):
    def test_build_word_document_returns_docx_bytes(self) -> None:
        payload = [
            {
                "text": "The system shall support role-based access control.",
                "classification": {"category": "Functional", "complexity": 3},
                "coverage": {"flag": "OK", "confidence": "HIGH"},
                "generated_response": {
                    "response": "Our platform supports RBAC through configurable roles and permissions.",
                    "key_capabilities": ["access_control.txt", "data_security.txt"],
                    "fit": "High",
                    "gap": "",
                },
            }
        ]

        document = build_word_document(payload)

        self.assertTrue(document.startswith(b"PK"))
        self.assertGreater(len(document), 100)


if __name__ == "__main__":
    unittest.main()
