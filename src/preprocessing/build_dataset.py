import json
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_BROWSER_DIR = BASE_DIR / "data" / "raw" / "browser"
RAW_NETWORK_FILE = BASE_DIR / "data" / "raw" / "network" / "network_flows.jsonl"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def count_network_events(performance_logs):
    network_count = 0
    script_count = 0

    for item in performance_logs:
        try:
            message = item.get("message", {})
            method = message.get("method", "")

            if method.startswith("Network."):
                network_count += 1

            params = message.get("params", {})
            response = params.get("response", {})
            mime_type = response.get("mimeType", "")

            if "javascript" in mime_type.lower():
                script_count += 1
        except Exception:
            continue

    return network_count, script_count


def load_browser_records():
    rows = []

    for file in RAW_BROWSER_DIR.glob("*.json"):
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        fp = data.get("fingerprint_signals", {})
        webgl = data.get("webgl_info", {}) or {}
        perf_logs = data.get("performance_logs", [])

        network_count, script_count = count_network_events(perf_logs)

        url_value = str(data.get("url", "")).lower()

        fingerprinting_sites = [
            "browserleaks.com",
            "coveryourtracks.eff.org"
        ]

        label = 1 if any(site in url_value for site in fingerprinting_sites) else 0

        row = {
            "timestamp": data.get("timestamp"),
            "url": data.get("url"),
            "page_title": data.get("page_title"),
            "language": fp.get("language"),
            "hardware_concurrency": fp.get("hardwareConcurrency"),
            "device_memory": fp.get("deviceMemory"),
            "screen_width": fp.get("screenWidth"),
            "screen_height": fp.get("screenHeight"),
            "plugins_length": fp.get("pluginsLength"),
            "mime_types_length": fp.get("mimeTypesLength"),
            "touch_points": fp.get("touchPoints"),
            "webdriver_flag": int(bool(fp.get("webdriver"))),
            "webgl_vendor": webgl.get("vendor"),
            "webgl_renderer": webgl.get("renderer"),
            "network_event_count": network_count,
            "script_response_count": script_count,
            "label": label
        }

        rows.append(row)

    return rows


def main():
    rows = load_browser_records()
    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("No browser records found. Run browser_session_collector.py first.")

    if "timestamp" not in df.columns:
        raise ValueError("Timestamp column is missing from the dataset.")

    if df["timestamp"].isna().all():
        raise ValueError("All timestamp values are missing. Recollect raw browser data.")

    output_file = PROCESSED_DIR / "dataset_v1.csv"
    df.to_csv(output_file, index=False)

    print(df[["timestamp", "url", "label"]])
    print("\nLabel counts:\n", df["label"].value_counts())
    print(f"\n[OK] Dataset created: {output_file}")


if __name__ == "__main__":
    main()
