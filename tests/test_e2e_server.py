"""Uji end-to-end: jalankan server Streamlit sungguhan dari direktori lain, lalu (jika ada browser) klik menu."""
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def server():
    pytest.importorskip("streamlit")
    pytest.importorskip("streamlit_option_menu")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true",
                          "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                         cwd=tempfile.gettempdir(), stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(90):
        try:
            if urllib.request.urlopen(url + "/_stcore/health", timeout=2).read() == b"ok":
                break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    else:
        p.kill(); pytest.fail("server tidak menyala: " + Path(log.name).read_text()[-800:])
    yield url, log.name
    p.terminate(); p.wait(timeout=20)


def test_server_sehat(server):
    url, log = server
    assert b"Streamlit" in urllib.request.urlopen(url).read()
    assert "Traceback" not in Path(log).read_text()


def test_browser_klik_menu(server):
    sync = pytest.importorskip("playwright.sync_api")
    url, log = server
    exe = os.environ.get("CHROME_PATH") or None
    with sync.sync_playwright() as pw:
        try:
            b = pw.chromium.launch(executable_path=exe, args=["--no-sandbox"])
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"browser tidak tersedia: {str(e)[:100]}")
        page = b.new_page()
        page.goto(url)
        page.get_by_role("heading", name="Prediksi Harga Multivitamin").wait_for(timeout=60000)
        menu = page.frame_locator("iframe[title*='option_menu']").first
        menu.get_by_text("Prediksi Harga").click()
        page.get_by_role("button", name="Prediksi", exact=True).click()
        page.get_by_text("Perkiraan median harga").wait_for(timeout=30000)
        menu.get_by_text("Informasi Model").click()
        page.get_by_text("Validasi prosedur seleksi").wait_for(timeout=30000)
        assert "Traceback" not in page.content()
        b.close()
    assert "Traceback" not in Path(log).read_text()
