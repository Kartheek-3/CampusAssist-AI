"""Launch the live Streamlit app and capture genuine execution screenshots via headless Chrome."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _wait_for_server(url: str, timeout_sec: float = 45.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit server did not become ready at {url} within {timeout_sec}s")


def _wait_idle(page, extra_sec: float = 1.0) -> None:
    # Wait until Streamlit's running indicator disappears
    try:
        page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=15000)
    except Exception:
        pass
    time.sleep(extra_sec)


def main() -> int:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    browser_exe = CHROME_PATH if CHROME_PATH.exists() else EDGE_PATH
    if not browser_exe.exists():
        raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge executable was found")

    port = 8502
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PROJECT_ROOT / "app.py"),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    try:
        print("Waiting for Streamlit server...", flush=True)
        _wait_for_server(f"http://127.0.0.1:{port}/_stcore/health", timeout_sec=60.0)
        print("Streamlit server is healthy. Launching headless Chrome...", flush=True)

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=str(browser_exe),
                headless=True,
                args=["--disable-gpu", "--no-sandbox"],
            )
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_selector("text=CampusAssist AI", timeout=60000)
            # Wait for model initialization banner in sidebar
            page.wait_for_selector("text=Semantic model ready", timeout=60000)
            _wait_idle(page, 1.5)

            # 1. Confident query on Intelligent Helpdesk (header + answer + top 3)
            page.get_by_role("button", name="When are the sem exams?").click()
            _wait_idle(page, 1.8)
            expanders = page.locator("summary:has-text('Top 3 matching FAQ questions')")
            if expanders.count() > 0:
                expanders.last.click()
                time.sleep(0.6)
            page.evaluate("window.scrollTo(0, 0)")
            time.sleep(0.3)
            page.screenshot(path=str(SCREENSHOTS_DIR / "01_helpdesk_confident.png"), full_page=True)
            print("Captured 01_helpdesk_confident.png", flush=True)

            # 2. Ambiguous + Unsupported queries
            page.get_by_role("button", name="Clear conversation").click()
            _wait_idle(page, 1.2)
            page.get_by_role("button", name="Tell me about fees.").click()
            _wait_idle(page, 1.8)
            page.get_by_role("button", name="What is the current price of Bitcoin?").click()
            _wait_idle(page, 1.8)
            page.screenshot(path=str(SCREENSHOTS_DIR / "02_helpdesk_ambiguous_unsupported.png"), full_page=True)
            print("Captured 02_helpdesk_ambiguous_unsupported.png", flush=True)

            # 3. Knowledge Base Explorer
            page.locator("label:has-text('Knowledge Base Explorer')").click()
            page.wait_for_selector("text=Total Valid FAQs", timeout=20000)
            page.wait_for_selector(".js-plotly-plot .main-svg", timeout=20000)
            _wait_idle(page, 1.5)
            page.screenshot(path=str(SCREENSHOTS_DIR / "03_kb_explorer.png"), full_page=True)
            print("Captured 03_kb_explorer.png", flush=True)

            # 4. Evaluation Dashboard
            page.locator("label:has-text('Evaluation Dashboard')").click()
            page.wait_for_selector("text=Model Comparison: TF-IDF vs Semantic vs Hybrid", timeout=20000)
            page.wait_for_selector(".js-plotly-plot .main-svg", timeout=20000)
            _wait_idle(page, 1.5)
            page.screenshot(path=str(SCREENSHOTS_DIR / "04_evaluation_dashboard.png"), full_page=True)
            print("Captured 04_evaluation_dashboard.png", flush=True)

            # 5. About & Methodology
            page.locator("label:has-text('About & Methodology')").click()
            page.wait_for_selector("text=System Architecture", timeout=20000)
            _wait_idle(page, 1.2)
            page.screenshot(path=str(SCREENSHOTS_DIR / "05_about_methodology.png"), full_page=True)
            print("Captured 05_about_methodology.png", flush=True)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
