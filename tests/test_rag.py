import unittest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestDocumentIntelligenceAgent(unittest.TestCase):
    def test_health(self):
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)

    def test_upload_and_hybrid_rag_chat(self):
        content = b"Kubernetes horizontal pod autoscaler scales replicas based on CPU utilization."
        up = client.post("/upload", files={"file": ("k8s.md", content, "text/markdown")})
        self.assertEqual(up.status_code, 200)
        self.assertGreaterEqual(up.json()["chunks_created"], 1)

        chat = client.post("/chat", json={"message": "How does Kubernetes horizontal pod autoscaler work?"})
        self.assertEqual(chat.status_code, 200)
        body = chat.json()
        self.assertEqual(body["method_used"], "rag")
        self.assertTrue(any("k8s.md" in c for c in body["citations"]))

    def test_tavily_fallback_on_unrelated_query(self):
        chat = client.post("/chat", json={"message": "xyzzyx unrelated quantum banana price"})
        self.assertEqual(chat.status_code, 200)
        self.assertEqual(chat.json()["method_used"], "web_search")

    def test_security_headers_and_invalid_upload_rejected(self):
        r = client.get("/health")
        self.assertEqual(r.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(r.headers.get("x-frame-options"), "DENY")
        bad = client.post("/upload", files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
