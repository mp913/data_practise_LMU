from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

from .controller import LiveTrainController

HTML_PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>FFN Live Training Control</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 20px; background: #111; color: #eee; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0; align-items: center; }
    button { padding: 8px 12px; cursor: pointer; border: 1px solid #444; background: #222; color: #eee; border-radius: 6px; }
    button:hover { background: #333; }
    button.danger { border-color: #a33; background: #3a1616; }
    button.primary { border-color: #3a7; background: #143324; }
    .mono { font-family: ui-monospace, monospace; }
    #pause-panel { display: none; padding: 12px; margin: 12px 0; border: 1px solid #d97706; background: #2b1d08; border-radius: 8px; }
    #pause-panel.active { display: block; }
    #saved-badge { display: none; margin-left: 8px; padding: 3px 8px; border-radius: 999px; background: #14532d; color: #86efac; font-size: 12px; }
    #saved-badge.show { display: inline-block; }
    svg { width: 780px; max-width: 100%; height: 240px; background: #181818; border: 1px solid #333; border-radius: 8px; display: block; margin-top: 12px; }
  </style>
</head>
<body>
  <h2 id="status">Status: IDLE</h2>
  <div class="mono" id="metrics"></div>
  <div class="mono" id="losses"></div>
  <div id="msg" style="opacity:.8;margin-top:6px;"></div>

  <div class="row">
    <button onclick="sendKey(' ')">Pause [Space]</button>
    <button onclick="sendKey('n')">Step +1 [n]</button>
  </div>

  <div id="pause-panel">
    <div>
      <strong>Paused</strong>
      <span id="saved-badge">Saved</span>
    </div>
    <div class="row" style="margin-bottom:0;">
      <button class="primary" onclick="sendKey('c')">Continue [c]</button>
      <button onclick="sendKey('s')">Save [s]</button>
      <button onclick="sendKey('b')">Save Best [b]</button>
      <button class="danger" onclick="sendKey('q')">Quit [q]</button>
    </div>
  </div>

  <div class="row">
    <button onclick="sendKey('-')">- Zoom Out</button>
    <button onclick="sendKey('+')">+ Zoom In</button>
    <button onclick="sendKey('ArrowLeft')">&lt;- Epochs -</button>
    <button onclick="sendKey('ArrowRight')">Epochs + -&gt;</button>
    <button onclick="sendKey('ArrowDown')">v LR</button>
    <button onclick="sendKey('ArrowUp')">^ LR</button>
  </div>

  <svg id="chart" viewBox="0 0 780 240">
    <rect x="56" y="16" width="708" height="192" fill="#141414" stroke="#2c2c2c" />
    <line x1="56" y1="112" x2="764" y2="112" stroke="#242424" stroke-dasharray="4 4" />
    <text id="y-max" x="6" y="26" fill="#9ca3af" font-size="11" font-family="monospace">-</text>
    <text id="y-mid" x="6" y="116" fill="#6b7280" font-size="11" font-family="monospace">-</text>
    <text id="y-min" x="6" y="208" fill="#9ca3af" font-size="11" font-family="monospace">-</text>
    <path id="train-path" fill="none" stroke="#38bdf8" stroke-width="2.5" d="" />
    <path id="val-path" fill="none" stroke="#f59e0b" stroke-width="2.5" d="" />
    <circle id="train-dot" cx="-20" cy="-20" r="4" fill="#38bdf8" />
    <circle id="val-dot" cx="-20" cy="-20" r="4" fill="#f59e0b" />
    <text id="chart-empty" x="410" y="118" text-anchor="middle" fill="#6b7280" font-size="13" font-family="monospace">Waiting for loss samples...</text>
  </svg>
  <div class="mono" style="font-size:12px;margin-top:6px;">
    <span style="color:#38bdf8;">■ Train Loss</span> &nbsp;
    <span style="color:#f59e0b;">■ Val Loss</span> &nbsp;
    <span id="chart-meta" style="opacity:.75;"></span>
  </div>

  <script>
    const history = [];
    const MAX_POINTS = 300;
    const PLOT_X = 56, PLOT_Y = 16, PLOT_W = 708, PLOT_H = 192;
    let savedUntil = 0;

    function toNum(v) {
      if (v === null || v === undefined || v === '') return null;
      const n = Number(v);
      return Number.isFinite(n) ? n : null;
    }

    function markSaved() {
      savedUntil = Date.now() + 4000;
      document.getElementById('saved-badge').classList.add('show');
    }

    function buildPath(key, minV, maxV) {
      const span = (maxV - minV) || 1e-12;
      const pts = [];
      const n = history.length;
      for (let i = 0; i < n; i++) {
        const v = history[i][key];
        if (v === null) continue;
        const x = n === 1 ? (PLOT_X + PLOT_W / 2) : (PLOT_X + (i / (n - 1)) * PLOT_W);
        const norm = (v - minV) / span;
        const y = PLOT_Y + (1 - Math.max(0, Math.min(1, norm))) * PLOT_H;
        pts.push([x, y]);
      }
      if (!pts.length) return { d: '', last: null };
      const d = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
      return { d, last: pts[pts.length - 1] };
    }

    function renderChart() {
      const vals = [];
      for (const p of history) {
        if (p.tr !== null) vals.push(p.tr);
        if (p.va !== null) vals.push(p.va);
      }
      const trPath = document.getElementById('train-path');
      const valPath = document.getElementById('val-path');
      const trDot = document.getElementById('train-dot');
      const valDot = document.getElementById('val-dot');
      const emptyTxt = document.getElementById('chart-empty');

      if (!vals.length) {
        trPath.setAttribute('d', '');
        valPath.setAttribute('d', '');
        trDot.setAttribute('cx', -20); trDot.setAttribute('cy', -20);
        valDot.setAttribute('cx', -20); valDot.setAttribute('cy', -20);
        emptyTxt.style.display = 'block';
        document.getElementById('y-max').textContent = '-';
        document.getElementById('y-mid').textContent = '-';
        document.getElementById('y-min').textContent = '-';
        document.getElementById('chart-meta').textContent = '';
        return;
      }

      emptyTxt.style.display = 'none';
      let minV = Math.min(...vals);
      let maxV = Math.max(...vals);
      if (minV === maxV) {
        const pad = Math.abs(minV) * 0.1 || 1e-3;
        minV -= pad;
        maxV += pad;
      }
      const midV = (minV + maxV) / 2;

      document.getElementById('y-max').textContent = maxV.toExponential(1);
      document.getElementById('y-mid').textContent = midV.toExponential(1);
      document.getElementById('y-min').textContent = minV.toExponential(1);

      const tr = buildPath('tr', minV, maxV);
      const va = buildPath('va', minV, maxV);
      trPath.setAttribute('d', tr.d);
      valPath.setAttribute('d', va.d);

      if (tr.last) {
        trDot.setAttribute('cx', tr.last[0].toFixed(1));
        trDot.setAttribute('cy', tr.last[1].toFixed(1));
      }
      if (va.last) {
        valDot.setAttribute('cx', va.last[0].toFixed(1));
        valDot.setAttribute('cy', va.last[1].toFixed(1));
      }
      document.getElementById('chart-meta').textContent = `(${history.length} pts | min ${minV.toExponential(2)} max ${maxV.toExponential(2)})`;
    }

    async function sendKey(key) {
      const k = String(key).toLowerCase();
      await fetch('/key', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({key})
      });
      if (k === 's' || k === 'b') markSaved();
      refresh();
    }

    async function refresh() {
      const r = await fetch('/snapshot', {cache: 'no-store'});
      const s = await r.json();
      const paused = Boolean(s.paused && !s.quit_requested);
      const state = s.quit_requested ? 'QUIT' : (s.paused ? 'PAUSED' : (s.running ? 'RUNNING' : 'IDLE'));

      document.getElementById('status').textContent = `Status: ${state}`;
      document.getElementById('pause-panel').classList.toggle('active', paused);
      if (Date.now() > savedUntil) {
        document.getElementById('saved-badge').classList.remove('show');
      }

      document.getElementById('metrics').textContent =
        `Epoch ${s.epoch} / ${s.target_epochs} | Step ${s.step_size} | LR ${Number(s.lr).toExponential(2)}`;
      document.getElementById('losses').textContent =
        `Train ${s.last_train_loss ?? '-'} | Val ${s.last_val_loss ?? '-'} | Best ${s.best_val} @ ${s.best_epoch} | ${Number(s.epochs_per_sec).toFixed(1)} ep/s`;
      document.getElementById('msg').textContent = `Last: ${s.last_message} (q=${s.pending_commands})`;

      const tr = toNum(s.last_train_loss);
      const va = toNum(s.last_val_loss);
      if (tr !== null || va !== null) {
        const prev = history[history.length - 1];
        if (!prev || prev.epoch !== s.epoch || prev.tr !== tr || prev.va !== va) {
          history.push({epoch: s.epoch, tr, va});
          if (history.length > MAX_POINTS) history.shift();
          renderChart();
        }
      }
    }

    window.addEventListener('keydown', (e) => {
      const keys = [' ', 'c', 'q', 's', 'b', 'n', '+', '=', '-', '_', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
      if (keys.includes(e.key) || keys.includes(e.key.toLowerCase())) {
        if ([' ', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) e.preventDefault();
        sendKey(e.key);
      }
    });
    setInterval(refresh, 300);
    refresh();
  </script>
</body>
</html>
"""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class LiveBrowserWindow:
    def __init__(
        self,
        controller: LiveTrainController,
        host: str = "127.0.0.1",
        port: int = 8765,
        probe_host: str = "127.0.0.1",
        on_quit: Optional[Callable[[], None]] = None,
    ) -> None:
        self.controller = controller
        self.host = host
        self.port = port
        self.probe_host = probe_host
        self.on_quit = on_quit
        self.quit_event = threading.Event()
        self._lock = threading.Lock()
        self._quit_triggered = False
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.attached: bool = False

    def _is_already_serving(self, timeout: float = 0.25) -> bool:
        url = f"http://{self.probe_host}:{self.port}/snapshot"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                if resp.status != 200:
                    return False
                payload = json.loads(resp.read().decode("utf-8"))
                return isinstance(payload, dict) and "epoch" in payload
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return False

    def start(self) -> str:
        with self._lock:
            if self._server is not None:
                return f"http://{self.probe_host}:{self.port}"
            if self._is_already_serving():
                self.attached = True
                return f"http://{self.probe_host}:{self.port}"

            ctrl = self.controller
            owner = self

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    path = self.path.split("?", 1)[0]
                    if path == "/snapshot":
                        body = json.dumps(asdict(ctrl.get_snapshot())).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    body = HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length else b"{}"
                    data = json.loads(raw.decode("utf-8") or "{}")
                    if self.path == "/key" and "key" in data:
                        key = str(data["key"])
                        if key.lower() == "b":
                            ctrl.enqueue("save_best")
                        else:
                            ctrl.handle_key(key)
                        if key.lower() == "q":
                            owner._trigger_quit()
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format: str, *args: object) -> None:
                    return

            server = _ReusableThreadingHTTPServer((self.host, self.port), Handler)
            thread = threading.Thread(
                target=server.serve_forever,
                name="ctrl-http-ui",
                daemon=True,
            )
            thread.start()
            self._server = server
            self._thread = thread
            self.attached = False
            return f"http://{self.probe_host}:{self.port}"

    def _trigger_quit(self) -> None:
        with self._lock:
            if self._quit_triggered:
                return
            self._quit_triggered = True
        self.quit_event.set()
        if self.on_quit is not None:
            threading.Thread(target=self.on_quit, name="ctrl-quit-cb", daemon=True).start()

    def close(self) -> None:
        with self._lock:
            server = self._server
            self._server = None
            self._thread = None
            self.attached = False
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
