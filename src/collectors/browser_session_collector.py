import json
import time
from datetime import datetime, UTC
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_BROWSER_DIR = BASE_DIR / "data" / "raw" / "browser"
RAW_BROWSER_DIR.mkdir(parents=True, exist_ok=True)


def build_driver():
    chrome_options = Options()
    chrome_options.binary_location = "/usr/bin/chromium"

    chrome_options.add_argument("--start-maximized")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")

    # Enable Chrome/Chromium performance logging
    chrome_options.set_capability("goog:loggingPrefs", {"performance": "ALL"})

    service = Service("/usr/bin/chromedriver")
    driver = webdriver.Chrome(service=service, options=chrome_options)
    return driver


def collect_fingerprint_signals(driver):
    script = """
    return {
        userAgent: navigator.userAgent || null,
        platform: navigator.platform || null,
        language: navigator.language || null,
        languages: navigator.languages || [],
        cookieEnabled: navigator.cookieEnabled || false,
        hardwareConcurrency: navigator.hardwareConcurrency || null,
        deviceMemory: navigator.deviceMemory || null,
        doNotTrack: navigator.doNotTrack || null,
        webdriver: navigator.webdriver || false,
        screenWidth: window.screen.width || null,
        screenHeight: window.screen.height || null,
        colorDepth: window.screen.colorDepth || null,
        pixelDepth: window.screen.pixelDepth || null,
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || null,
        pluginsLength: navigator.plugins ? navigator.plugins.length : 0,
        mimeTypesLength: navigator.mimeTypes ? navigator.mimeTypes.length : 0,
        touchPoints: navigator.maxTouchPoints || 0
    };
    """
    return driver.execute_script(script)


def collect_canvas_fingerprint(driver):
    script = """
    try {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        ctx.textBaseline = 'top';
        ctx.font = '16px Arial';
        ctx.fillStyle = '#f60';
        ctx.fillRect(10, 10, 100, 40);
        ctx.fillStyle = '#069';
        ctx.fillText('browser-fp-ml-test', 12, 15);
        return canvas.toDataURL();
    } catch (e) {
        return null;
    }
    """
    return driver.execute_script(script)


def collect_webgl_info(driver):
    script = """
    try {
        const canvas = document.createElement('canvas');
        const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
        if (!gl) return null;

        const debugInfo = gl.getExtension('WEBGL_debug_renderer_info');
        return {
            vendor: debugInfo ? gl.getParameter(debugInfo.UNMASKED_VENDOR_WEBGL) : null,
            renderer: debugInfo ? gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) : null,
            version: gl.getParameter(gl.VERSION),
            shadingLanguageVersion: gl.getParameter(gl.SHADING_LANGUAGE_VERSION)
        };
    } catch (e) {
        return null;
    }
    """
    return driver.execute_script(script)


def collect_performance_logs(driver):
    logs = driver.get_log("performance")
    parsed_logs = []

    for entry in logs:
        try:
            message = json.loads(entry["message"])
            parsed_logs.append(message)
        except Exception:
            continue

    return parsed_logs


def collect_session(url):
    driver = build_driver()

    try:
        driver.get(url)
        time.sleep(8)  # allow scripts and network requests to load

        session_data = {
            "timestamp": datetime.now(UTC).isoformat(),
            "url": url,
            "page_title": driver.title,
            "fingerprint_signals": collect_fingerprint_signals(driver),
            "canvas_fingerprint": collect_canvas_fingerprint(driver),
            "webgl_info": collect_webgl_info(driver),
            "performance_logs": collect_performance_logs(driver)
        }

        safe_name = url.replace("https://", "").replace("http://", "").replace("/", "_")
        timestamp_safe = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        output_file = RAW_BROWSER_DIR / f"{timestamp_safe}_{safe_name}.json"

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=4)

        print(f"[OK] Browser session saved: {output_file}")

    finally:
        driver.quit()


if __name__ == "__main__":
    test_urls = [
    "https://browserleaks.com/canvas",
    "https://example.com/",
    "https://browserleaks.com/webgl",
    "https://www.wikipedia.org/",
    "https://coveryourtracks.eff.org/",
    "https://www.python.org/"
]

    for url in test_urls:
        collect_session(url)
