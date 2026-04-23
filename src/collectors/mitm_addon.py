import json
from datetime import datetime
from pathlib import Path

from mitmproxy import http


BASE_DIR = Path(__file__).resolve().parents[2]
RAW_NETWORK_DIR = BASE_DIR / "data" / "raw" / "network"
RAW_NETWORK_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_NETWORK_DIR / "network_flows.jsonl"


class NetworkLogger:
    def request(self, flow: http.HTTPFlow) -> None:
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "method": flow.request.method,
            "url": flow.request.pretty_url,
            "host": flow.request.host,
            "path": flow.request.path,
            "scheme": flow.request.scheme,
            "port": flow.request.port,
            "headers": dict(flow.request.headers),
        }

        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


addons = [NetworkLogger()]
