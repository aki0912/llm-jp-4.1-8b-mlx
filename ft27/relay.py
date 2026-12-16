"""Local Docker Desktop bridge. Never expose Colab's administration endpoints."""

import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROUTE = "/v1/chat/completions"


def post(port, body):
    conn = HTTPConnection("127.0.0.1", port, timeout=7200)
    try:
        conn.request("POST", ROUTE, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def bridge(port, upstream, models, log):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != ROUTE:
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4_194_304:
                    return self.send_error(413)
                body = self.rfile.read(size)
                request = json.loads(body)
                model = request["model"]
                if model not in models or request.get("stream"):
                    return self.send_error(400)
            except (ValueError, KeyError, TypeError):
                return self.send_error(400)

            start = time.monotonic()
            try:
                with ThreadPoolExecutor(1) as pool:
                    response = pool.submit(post, upstream, body)
                    # Avoid idle connection drops on long, non-streaming requests.
                    while not wait([response], timeout=10).done:
                        self.send_response_only(100)
                        self.end_headers()
                    status, data = response.result()
                result = json.loads(data)
                if status == 200 and result.get("model") != model:
                    return self.send_error(502, "Unexpected model")
            except (OSError, ValueError):
                return self.send_error(502)

            usage = result.get("usage") or {}
            record = dict(
                model=model,
                status=status,
                start_monotonic=start,
                seconds=round(time.monotonic() - start, 3),
                finish_reason=((result.get("choices") or [{}])[0] or {}).get("finish_reason"),
                tokens=usage.get("completion_tokens"),
                prompt=usage.get("prompt_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            )
            with log.open("a") as out:
                print(json.dumps(record), file=out)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
