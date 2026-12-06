from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_TIERS = {"Critical", "High", "Medium", "Low"}
_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_get(url: str, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
            return resp.status, resp.headers.get("content-type", ""), resp.read().decode("utf-8")
    except HTTPError as err:
        try:
            return err.code, err.headers.get("content-type", ""), err.read().decode("utf-8")
        finally:
            err.close()


def _http_post_json(url: str, payload: dict, timeout: float = 30.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        try:
            return err.code, json.loads(err.read().decode("utf-8"))
        finally:
            err.close()


class TestSystemIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

        env = os.environ.copy()
        env["LOG_REQUESTS"] = "0"
        env["DISABLE_FAISS_WARMUP"] = "1"
        env["PYTHONUTF8"] = "1"

        cls._stdout_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        cls._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        cls.proc = subprocess.Popen(
            [
                sys.executable,
                str(REPO_ROOT / "app.py"),
                "--no-browser",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=cls._stdout_file,
            stderr=cls._stderr_file,
        )

        deadline = time.monotonic() + 20.0
        last_err = None
        while time.monotonic() < deadline:
            if cls.proc.poll() is not None:
                cls._stdout_file.seek(0)
                cls._stderr_file.seek(0)
                out = cls._stdout_file.read()
                err = cls._stderr_file.read()
                raise RuntimeError(
                    f"Server exited prematurely (code={cls.proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                )
            try:
                status, _, body = _http_get(f"{cls.base_url}/api/health", timeout=1.0)
                if status == 200 and json.loads(body).get("svm_ready"):
                    return
            except Exception as exc:
                last_err = exc
            time.sleep(0.25)

        cls.tearDownClass()
        raise TimeoutError(f"Server did not become healthy within 20s: {last_err}")

    @classmethod
    def tearDownClass(cls):
        proc = getattr(cls, "proc", None)
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for fh_attr in ("_stdout_file", "_stderr_file"):
            fh = getattr(cls, fh_attr, None)
            if fh is not None:
                fh.close()

    def test_sit_01_live_health(self):
        status, _, body = _http_get(f"{self.base_url}/api/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["svm_ready"])

    def test_sit_02_live_frontend_static_serving(self):
        status_html, ct_html, html = _http_get(f"{self.base_url}/")
        self.assertEqual(status_html, 200)
        self.assertIn("text/html", ct_html)
        self.assertIn("/static/app.js", html)

        status_css, ct_css, _ = _http_get(f"{self.base_url}/static/styles.css")
        self.assertEqual(status_css, 200)
        self.assertIn("text/css", ct_css)

        status_js, ct_js, js = _http_get(f"{self.base_url}/static/app.js")
        self.assertEqual(status_js, 200)
        self.assertIn("javascript", ct_js)
        for route in ("/api/health", "/api/examples", "/api/classify", "/api/analyze"):
            self.assertIn(route, js)

    def test_sit_03_live_bilingual_classification(self):
        posts = [
            "Massive earthquake collapsed buildings, people trapped inside and need medical rescue!",
            "แผ่นดินไหวรุนแรง อาคารพังถล่ม มีผู้ติดค้างภายใน ต้องการความช่วยเหลือด่วน",
            "Weather is sunny and parks are open as usual today.",
            "วันนี้อากาศแจ่มใส สวนสาธารณะเปิดให้บริการตามปกติ",
        ]
        for text in posts:
            status, data = _http_post_json(f"{self.base_url}/api/classify", {"text": text})
            self.assertEqual(status, 200)
            self.assertIn(data["severity"], VALID_TIERS)
            self.assertEqual(set(data["probabilities"].keys()), VALID_TIERS)
            self.assertAlmostEqual(sum(data["probabilities"].values()), 1.0, places=5)
            self.assertIsInstance(data["latency_ms"], int)
            if data["severity"] in {"Critical", "High"}:
                self.assertEqual(len(data["emergency_contacts"]), 4)
            else:
                self.assertEqual({c["number"] for c in data["emergency_contacts"]}, {"1784", "1669"})

    def test_sit_04_live_input_validation(self):
        invalid_classify = [
            {},
            {"text": ""},
            {"text": "   "},
            {"text": "x" * 5001},
        ]
        for payload in invalid_classify:
            status, _ = _http_post_json(f"{self.base_url}/api/classify", payload)
            self.assertIn(status, {400, 422})

        for k in (0, 11):
            status, _ = _http_post_json(f"{self.base_url}/api/analyze", {"text": "flood alert", "k": k})
            self.assertIn(status, {400, 422})

    def test_sit_05_examples_catalog_sweep(self):
        status, _, body = _http_get(f"{self.base_url}/api/examples")
        self.assertEqual(status, 200)
        examples = json.loads(body)["examples"]
        self.assertGreaterEqual(len(examples), 7)
        for ex in examples:
            c_status, c_data = _http_post_json(f"{self.base_url}/api/classify", {"text": ex["text"]})
            self.assertEqual(c_status, 200)
            self.assertIn(c_data["severity"], VALID_TIERS)

    def test_sit_06_live_analyze_graceful_degradation(self):
        status, data = _http_post_json(
            f"{self.base_url}/api/analyze",
            {"text": "Flash flood warning! Residents in low-lying areas are evacuating.", "k": 3},
            timeout=60.0,
        )
        self.assertEqual(status, 200)
        for key in (
            "severity",
            "cleaned_text",
            "decision_scores",
            "probabilities",
            "emergency_contacts",
            "retrieved_docs",
            "advice",
            "gemini_ok",
            "gemini_error",
            "latency_ms",
        ):
            self.assertIn(key, data)
        self.assertIn(data["severity"], VALID_TIERS)
        self.assertIsInstance(data["retrieved_docs"], list)
        self.assertIsInstance(data["gemini_ok"], bool)

    def test_sit_07_concurrent_http_stability(self):
        def call_health(_idx: int) -> int:
            status, _, _ = _http_get(f"{self.base_url}/api/health")
            return status

        def call_classify(idx: int) -> int:
            status, _ = _http_post_json(
                f"{self.base_url}/api/classify",
                {"text": f"Urgent flood evacuation needed in district {idx}"},
            )
            return status

        with ThreadPoolExecutor(max_workers=8) as pool:
            health_codes = list(pool.map(call_health, range(8)))
            classify_codes = list(pool.map(call_classify, range(8)))

        self.assertEqual(health_codes, [200] * 8)
        self.assertEqual(classify_codes, [200] * 8)

    def test_sit_08_live_analyze_stream_flow(self):
        import http.client

        payload = json.dumps(
            {"text": "Flash flood warning! Residents in low-lying areas are evacuating.", "k": 3}
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60.0)
        resp = None
        events = []
        try:
            conn.request(
                "POST",
                "/api/analyze/stream",
                body=payload,
                headers={"Content-Type": "application/json", "Connection": "close"},
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("content-type", ""))
            buf = ""
            import codecs
            decoder = codecs.getincrementaldecoder("utf-8")()
            while True:
                chunk = resp.read1(4096)
                if not chunk:
                    buf += decoder.decode(b"", final=True)
                    break
                buf += decoder.decode(chunk)
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if line.startswith("data: "):
                        event = json.loads(line[len("data: "):])
                        events.append(event)
                if events and events[-1].get("stage") == "done":
                    break
        finally:
            if resp is not None:
                resp.close()
            conn.close()

        self.assertEqual([e["stage"] for e in events], ["svm", "faiss", "done"])
        svm_ev, faiss_ev, done_ev = events
        self.assertIn(svm_ev["severity"], VALID_TIERS)
        self.assertEqual(set(svm_ev["probabilities"].keys()), VALID_TIERS)
        self.assertAlmostEqual(sum(svm_ev["probabilities"].values()), 1.0, places=5)
        self.assertIsInstance(svm_ev["emergency_contacts"], list)
        self.assertIsInstance(faiss_ev["faiss_ok"], bool)
        self.assertIsInstance(faiss_ev["retrieved_docs"], list)
        self.assertIsInstance(done_ev["gemini_ok"], bool)
        self.assertIsInstance(done_ev["latency_ms"], int)


if __name__ == "__main__":
    unittest.main()
