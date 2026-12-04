#!/usr/bin/env python3
"""Runs the web demos' end-to-end specs in headless Chrome, over the DevTools protocol.

    driver.py --chrome BIN --profile DIR --base URL --out DIR [--media DIR] [--serve DIR]
              [--commit SHA] SPEC...

With --serve, the driver serves DIR at --base, which must then be http://localhost:<port>/.

Each SPEC is a demo's `web/e2e.json`:

    {
      "path": "sd15/",              page under --base, as deployed on demo.tract.rs
      "name": "landing",            in the results, when not the path
      "query": "?backend=wgpu",     appended to the page's URL
      "build_json": false,          the page has no build.json for --commit to check
      "timeout": 1800,              seconds for the whole demo
      "media": {                    files fetched once into --media, checked against their hash
        "<key>": {"url": "...", "sha256": "..."}
      },
      "camera": "<key>",            Chrome's fake camera plays this .y4m
      "microphone": "<key>",        Chrome's fake microphone plays this .wav, in a loop
      "progress": "<js>",           logged whenever its value changes
      "fail": "<js>",               a string when the page shows an error, else falsy
      "steps": [
        {"wait": "<js>"},           poll until truthy (and `fail` stays falsy)
        {"run": "<js>"},            evaluate once
        {"file": "<css selector>", "media": "<key>"},
                                    choose that file in that file input
        {"check": "<js>"}           null or "" when good, else the reason it is not; or
                                    {fail: <that>, info: <a measurement to log>}
      ]
    }

Expressions run in the page, awaited, with the spec itself bound to `SPEC`. Exceptions thrown in
the page or its workers fail the demo. Each demo runs in its own Chrome on the shared profile,
and gets a screenshot in --out; results.json and summary.md sum them up. Standard library only,
Python 3.9.
"""

import argparse
import base64
import functools
import hashlib
import http.server
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

POLL = 1.0
# A hung browser fails the demo instead of the job's timeout.
CALL_TIMEOUT = 120


class Tab:
    """One page target and the workers it spawns, on a flat DevTools session."""

    def __init__(self, port, url):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
        self.target = json.load(urllib.request.urlopen(req, timeout=30))
        self.port = port
        path = self.target["webSocketDebuggerUrl"].split(f":{port}", 1)[1]
        self.sock = socket.create_connection(("127.0.0.1", port))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
        )
        self.buf = b""
        while b"\r\n\r\n" not in self.buf:
            self.buf += self.sock.recv(4096)
        self.buf = self.buf.split(b"\r\n\r\n", 1)[1]
        self.next_id = 0
        self.errors = []
        self.console_errors = []
        self.call("Runtime.enable")
        self.call("Log.enable")
        self.call("Page.enable")
        self.call("Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=False, flatten=True)
        self.call("Page.navigate", url=url)

    def close(self):
        try:
            self.sock.close()
        finally:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/close/{self.target['id']}", timeout=30)

    def _frame(self):
        """Pops one whole frame off the buffer: (header byte, payload), or None for a partial one."""
        if len(self.buf) < 2:
            return None
        n, at = self.buf[1] & 0x7F, 2
        if n == 126:
            if len(self.buf) < 4:
                return None
            n, at = struct.unpack(">H", self.buf[2:4])[0], 4
        elif n == 127:
            if len(self.buf) < 10:
                return None
            n, at = struct.unpack(">Q", self.buf[2:10])[0], 10
        if len(self.buf) < at + n:
            return None
        head, payload, self.buf = self.buf[0], self.buf[at : at + n], self.buf[at + n :]
        return head, payload

    def _send(self, obj):
        data = json.dumps(obj).encode()
        n = len(data)
        if n < 126:
            head = bytes([0x81, 0x80 | n])
        elif n < 65536:
            head = bytes([0x81, 0x80 | 126]) + struct.pack(">H", n)
        else:
            head = bytes([0x81, 0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _recv(self, timeout):
        """The next message; socket.timeout after `timeout` seconds, with the buffer intact."""
        deadline = time.time() + timeout
        msg = b""
        while True:
            frame = self._frame()
            if frame is None:
                left = deadline - time.time()
                if left <= 0:
                    raise socket.timeout()
                self.sock.settimeout(left)
                chunk = self.sock.recv(1 << 20)
                if not chunk:
                    raise ConnectionError("DevTools connection closed")
                self.buf += chunk
                continue
            head, payload = frame
            if head & 0x0F in (0x8, 0x9, 0xA):
                continue
            msg += payload
            if head & 0x80:
                return json.loads(msg)

    def _post(self, method, session=None, **params):
        self.next_id += 1
        msg = {"id": self.next_id, "method": method, "params": params}
        if session:
            msg["sessionId"] = session
        self._send(msg)
        return self.next_id

    def call(self, method, **params):
        i = self._post(method, **params)
        deadline = time.time() + CALL_TIMEOUT
        while True:
            try:
                m = self._recv(deadline - time.time())
            except socket.timeout:
                raise TimeoutError(f"Chrome did not answer {method} within {CALL_TIMEOUT} s") from None
            if m.get("id") == i and "sessionId" not in m:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m.get("result", {})
            self._event(m)

    def _event(self, m):
        method, params, session = m.get("method"), m.get("params", {}), m.get("sessionId")
        where = "worker" if session else "page"
        if method == "Target.attachedToTarget":
            child = params["sessionId"]
            self._post("Runtime.enable", session=child)
            self._post("Runtime.runIfWaitingForDebugger", session=child)
        elif method == "Runtime.exceptionThrown":
            d = params["exceptionDetails"]
            text = d.get("exception", {}).get("description") or d.get("text", "")
            self.errors.append(f"{where} exception: {text}")
            log(f"  {where} exception: {first_lines(text)}")
        elif method == "Runtime.consoleAPICalled" and params.get("type") in ("error", "warning", "log", "info"):
            args = " ".join(str(a.get("value", a.get("description", ""))) for a in params.get("args", []))
            if params["type"] == "error":
                self.console_errors.append(args)
            log(f"  {where} console.{params['type']}: {first_lines(args)}")
        elif method == "Log.entryAdded":
            e = params["entry"]
            log(f"  {where} log {e.get('level')}/{e.get('source')}: {first_lines(e.get('text', ''))}")

    def eval(self, expr, spec):
        wrapped = f"(async (SPEC) => ({expr}))({json.dumps(spec)})"
        r = self.call("Runtime.evaluate", expression=wrapped, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            d = r["exceptionDetails"]
            raise RuntimeError(d.get("exception", {}).get("description") or d.get("text"))
        return r.get("result", {}).get("value")

    def pump(self, seconds):
        """Handles the events that arrive within `seconds`."""
        deadline = time.time() + seconds
        try:
            while True:
                self._event(self._recv(deadline - time.time()))
        except socket.timeout:
            pass

    def set_file(self, selector, path):
        root = self.call("DOM.getDocument")["root"]["nodeId"]
        node = self.call("DOM.querySelector", nodeId=root, selector=selector)["nodeId"]
        if not node:
            raise AssertionError(f"no {selector} in the page")
        self.call("DOM.setFileInputFiles", nodeId=node, files=[os.path.abspath(path)])

    def screenshot(self, path):
        self.call("Emulation.setDeviceMetricsOverride", width=1280, height=1000, deviceScaleFactor=1, mobile=False)
        shot = self.call("Page.captureScreenshot", format="png", captureBeyondViewport=True)
        with open(path, "wb") as f:
            f.write(base64.b64decode(shot["data"]))


def log(text):
    print(text, flush=True)


def first_lines(text, n=4):
    lines = str(text).splitlines()
    return "\n    ".join(lines[:n]) + (" …" if len(lines) > n else "")


def fetch_media(spec, media_dir):
    """Paths of the spec's media, downloaded into media_dir unless already there."""
    paths = {}
    for key, m in spec.get("media", {}).items():
        path = os.path.join(media_dir, m["sha256"] + "-" + os.path.basename(m["url"]))
        if not os.path.exists(path):
            os.makedirs(media_dir, exist_ok=True)
            # curl, not urllib: the CDN turns away clients that are not browsers or curl.
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", path + ".part", m["url"]], check=True)
            with open(path + ".part", "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            if digest != m["sha256"]:
                os.remove(path + ".part")
                raise AssertionError(f"{m['url']} has sha256 {digest}, expected {m['sha256']}")
            os.rename(path + ".part", path)
        paths[key] = path
    return paths


def run_demo(chrome, base, spec_path, out, media_dir, commit):
    spec = json.load(open(spec_path))
    name = spec.get("name") or spec["path"].strip("/")
    url = base.rstrip("/") + "/" + spec["path"] + spec.get("query", "")
    deadline = time.time() + spec.get("timeout", 600)
    result = {"demo": name, "url": url, "ok": False, "reason": None, "seconds": None}
    t0 = time.time()
    log(f"== {name}: {url}")

    try:
        media = fetch_media(spec, media_dir)
    except Exception as e:
        result["reason"] = f"media: {e}"
        log(f"  FAIL {result['reason']}")
        return result
    flags = []
    if "camera" in spec:
        flags.append(f"--use-file-for-fake-video-capture={media[spec['camera']]}")
    if "microphone" in spec:
        # Chrome's sandbox keeps the audio service from opening the file.
        flags += [f"--use-file-for-fake-audio-capture={media[spec['microphone']]}", "--no-sandbox"]
    browser = os.path.join(out, f"{name}.chrome.log")
    tab = None
    try:
        chrome.start(flags, browser)
        tab = Tab(chrome.port, url)
        last = None

        # Page.navigate returns before the document commits: until then the steps would be
        # evaluated against about:blank.
        while not tab.eval(f"location.href.startsWith({json.dumps(url)}) && document.readyState !== 'loading'", spec):
            if time.time() > deadline:
                raise AssertionError("the page did not load")
            tab.pump(POLL)

        if commit and spec.get("build_json", True):
            # The page fetches it: the CDN turns away clients that are not browsers.
            built = tab.eval("fetch('build.json', { cache: 'no-store' }).then((r) => r.json())", spec)
            if built.get("commit") != commit or built.get("dirty"):
                raise AssertionError(f"build.json is {built}, expected {commit}")

        def poll_once():
            nonlocal last
            tab.pump(POLL)
            if tab.errors:
                raise AssertionError(tab.errors[0])
            if spec.get("progress"):
                now = tab.eval(spec["progress"], spec)
                if now != last:
                    log(f"  {time.time() - t0:7.1f}s {first_lines(now, 2)}")
                    last = now
            if spec.get("fail"):
                why = tab.eval(spec["fail"], spec)
                if why:
                    raise AssertionError(f"page error: {why}")

        for step in spec["steps"]:
            if "wait" in step:
                while not tab.eval(step["wait"], spec):
                    if time.time() > deadline:
                        raise AssertionError(f"timed out waiting for {step['wait']}")
                    poll_once()
                poll_once()
            elif "run" in step:
                tab.eval(step["run"], spec)
            elif "file" in step:
                tab.set_file(step["file"], media[step["media"]])
            elif "check" in step:
                why = tab.eval(step["check"], spec)
                info = ""
                if isinstance(why, dict):
                    why, info = why.get("fail"), f" ({why.get('info')})"
                if why:
                    raise AssertionError(f"check failed: {why}{info}")
                log(f"  check ok: {step.get('name', step['check'][:60])}{info}")
        result["ok"] = True
    except Exception as e:
        result["reason"] = str(e)
        if tab and tab.console_errors:
            first = " ".join(tab.console_errors[0].splitlines()[:2])
            result["reason"] = f"{first} / {str(e).splitlines()[0]}"
        log(f"  FAIL {first_lines(e, 6)}")
    finally:
        result["seconds"] = round(time.time() - t0, 1)
        if tab:
            try:
                tab.screenshot(os.path.join(out, f"{name}.png"))
            except Exception as e:
                log(f"  no screenshot: {e}")
            try:
                tab.close()
            except Exception:
                pass
        chrome.stop()
    if not result["ok"] and os.path.exists(browser):
        with open(browser, errors="replace") as f:
            tail = [l for l in f.read().splitlines() if "CVDisplayLinkCreateWithCGDisplay" not in l][-30:]
        log(f"  tail of {os.path.basename(browser)}:\n    " + "\n    ".join(tail))
    log(f"  {'ok' if result['ok'] else 'FAILED'} in {result['seconds']} s")
    return result


class NoStore(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".mjs": "text/javascript", ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def serve(directory, base):
    port = int(re.match(r"http://localhost:(\d+)/?$", base).group(1))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(NoStore, directory=directory))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"serving {directory} at {base}")


class Chrome:
    """Starts and stops Chrome on one profile; the profile keeps the demos' caches."""

    def __init__(self, binary, profile, port):
        self.binary, self.profile, self.port, self.proc = binary, profile, port, None

    def start(self, extra_flags, log_path):
        flags = [
            "--headless=new",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--enable-unsafe-webgpu",
            "--use-mock-keychain",
            "--password-store=basic",
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
        ] + extra_flags + ["about:blank"]
        self.proc = subprocess.Popen([self.binary] + flags, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
        for _ in range(60):
            try:
                version = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=5))
                log(f"  {version['Browser']}{' ' + ' '.join(extra_flags) if extra_flags else ''}")
                return log_path
            except OSError:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError("Chrome did not open its DevTools port")

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None


def run_demo_retrying(chrome, base, spec_path, out, media_dir, commit):
    """Runs a demo, and once more in a fresh Chrome if it fails: a demo fails only when both runs
    fail, and one that passes on its second run carries its first failure as `flaky`."""
    first = run_demo(chrome, base, spec_path, out, media_dir, commit)
    if first["ok"]:
        return first
    log(f"  retrying {first['demo']}")
    second = run_demo(chrome, base, spec_path, out, media_dir, commit)
    second["flaky"] = first["reason"]
    return second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--base", required=True, help="site root, as http://localhost:8123/ or https://demo.tract.rs/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve", help="directory to serve at --base")
    ap.add_argument("--media", help="cache of the specs' media (default: <out>/media)")
    ap.add_argument("--commit", help="fail unless every demo's build.json names this clean commit")
    ap.add_argument("--port", type=int, default=9333)
    ap.add_argument("specs", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.serve:
        serve(args.serve, args.base)

    chrome = Chrome(args.chrome, args.profile, args.port)
    media_dir = args.media or os.path.join(args.out, "media")
    log(f"profile {args.profile}")
    try:
        results = [
            run_demo_retrying(chrome, args.base, s, args.out, media_dir, args.commit) for s in args.specs
        ]
    finally:
        chrome.stop()

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(f"### Web demos on {args.base}\n\n| demo | result | time |\n|---|---|---|\n")
        for r in results:
            reason = re.sub(r"\s+", " ", r["reason"] or r.get("flaky") or "")[:200].replace("|", "\\|")
            verdict = ("⚠️ passed on retry, first run: " + reason if r.get("flaky") else "✅") if r["ok"] else "❌ " + reason
            f.write(f"| {r['demo']} | {verdict} | {r['seconds']} s |\n")
    failed = [r["demo"] for r in results if not r["ok"]]
    flaky = [r["demo"] for r in results if r["ok"] and r.get("flaky")]
    if flaky:
        log(f"passed on retry: {', '.join(flaky)}")
    log(f"failed: {', '.join(failed)}" if failed else "all demos ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
