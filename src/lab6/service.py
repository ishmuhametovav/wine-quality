"""Single-process FastAPI service with an atomic in-memory model pointer."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Lock
import time

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.lab6.config import CONFIG, ROOT, PredictRequest, PredictResponse, PromoteRequest, SwitchResponse, load_config
from src.lab6.models import load_models, predict_version


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


class Registry:
    """Serialize pointer publication; predictions keep a snapshot of the old/new object."""
    def __init__(self, cfg, models, path):
        self.models, self.path, self.lock = models, path, Lock()
        self.active = models[cfg.baseline]
        versions = {k: {**m.description(), "status": "preparing"} for k, m in models.items()}
        history = [{"sequence": 0, "timestamp": now(), "version": k, "from": None, "to": "preparing",
                    "reason": "registered; hash and model checked during startup"} for k in models]
        for key, status in ((cfg.baseline, "active"), (cfg.candidate, "trial")):
            versions[key]["status"] = status
            history.append({"sequence": 0, "timestamp": now(), "version": key, "from": "preparing",
                            "to": status, "reason": "initial working model" if status == "active" else "candidate ready"})
        self.value = {"active": cfg.baseline, "previous": None, "sequence": 0, "versions": versions,
                      "history": history}
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if set(previous["versions"]) != set(models) or previous["active"] not in models:
                raise ValueError("Saved registry versions mismatch")
            if previous["previous"] is not None and previous["previous"] not in models:
                raise ValueError("Unknown rollback version")
            for k, m in models.items():
                if any(previous["versions"][k][field] != m.description()[field]
                       for field in ("version", "path", "sha256", "source_run_id")):
                    raise ValueError("Saved registry model identity mismatch")
                # Current startup independently verifies and reconstructs metadata.
                status = previous["versions"][k]["status"]
                if status not in ("trial", "active", "retired") or ((status == "active") != (previous["active"] == k)):
                    raise ValueError("Invalid saved registry status")
                previous["versions"][k] = {**m.description(), "status": status}
            self.value = previous
            self.active = models[previous["active"]]
        atomic_json(path, self.value)

    def snapshot(self):
        with self.lock:
            return self.active

    def state(self):
        with self.lock:
            return json.loads(json.dumps(self.value))

    def switch(self, version=None):
        """None means rollback; repeated commands with no change are idempotent."""
        with self.lock:
            target = version if version is not None else self.value["previous"]
            old = self.active.version
            if target is None or old == target:
                return {"active": old, "changed": False, "sequence": self.value["sequence"]}
            value = json.loads(json.dumps(self.value))
            sequence = value["sequence"] + 1
            reason = "promote requested version" if version is not None else "rollback to previous version"
            for key, status in ((old, "retired"), (target, "active")):
                item = value["versions"][key]
                value["history"].append({"sequence": sequence, "timestamp": now(), "version": key,
                                         "from": item["status"], "to": status, "reason": reason})
                item["status"] = status
            value.update(active=target, previous=old if version is not None else None, sequence=sequence)
            # Persist first, then atomically publish the new object; no model reload.
            atomic_json(self.path, value)
            self.value, self.active = value, self.models[target]
            return {"active": target, "changed": True, "sequence": sequence}


class Metrics:
    def __init__(self):
        self.lock = Lock()
        self.started = time.monotonic()
        self.http = Counter()
        self.by_version = Counter()
        self.accepted = self.refused = 0
        self.latencies = deque(maxlen=10000)

    def response(self, path, status, seconds):
        with self.lock:
            self.http[(path, status)] += 1
            if path == "/predict" and status == 200:
                self.latencies.append(seconds * 1000)

    def prediction(self, result):
        with self.lock:
            self.by_version[result["version"]] += 1
            self.accepted += int(result["accepted"])
            self.refused += int(not result["accepted"])

    def snapshot(self, active):
        with self.lock:
            vals = list(self.latencies)
            ms = np.percentile(vals, [50, 95, 99]).tolist() if vals else [0.0] * 3
            return {"active": active, "uptime_seconds": time.monotonic() - self.started,
                    "http_total": sum(self.http.values()),
                    "http_5xx": sum(n for (_, code), n in self.http.items() if code >= 500),
                    "http_4xx": sum(n for (_, code), n in self.http.items() if 400 <= code < 500),
                    "http_by_endpoint": [{"path": path, "status": status, "count": n}
                                         for (path, status), n in sorted(self.http.items())],
                    "predictions": self.accepted + self.refused, "accepted": self.accepted, "refused": self.refused,
                    "by_version": dict(self.by_version), "latency_ms": dict(zip(("p50", "p95", "p99"), ms)),
                    "latency_window": len(vals)}


class ServiceState:
    def __init__(self, cfg, registry_path):
        models, self.params = load_models(cfg)
        self.registry = Registry(cfg, models, registry_path)
        self.metrics = Metrics()

    def predict(self, req):
        result = predict_version(self.registry.snapshot(), self.params, req)
        self.metrics.prediction(result)
        return result


def create_app(cfg, registry_path):
    state = ServiceState(cfg, registry_path)
    app = FastAPI(title="Wine Quality", version="1.0")
    app.state.service = state

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        # Do not echo arbitrary input (including NaN, which is not valid JSON).
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            state.metrics.response(request.url.path, status, time.perf_counter() - start)

    @app.get("/health")
    def health():
        return {"status": "ok", "active": state.registry.snapshot().version}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        return state.predict(req)

    @app.get("/metrics")
    def metrics():
        return state.metrics.snapshot(state.registry.snapshot().version)

    @app.get("/models")
    def models():
        return state.registry.state()

    @app.post("/promote", response_model=SwitchResponse)
    def promote(req: PromoteRequest):
        return state.registry.switch(req.version)

    @app.post("/rollback", response_model=SwitchResponse)
    def rollback():
        return state.registry.switch()

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--port", type=int)
    parser.add_argument("--registry", type=Path, default=ROOT / "data/service/lab6/registry.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    uvicorn.run(create_app(cfg, args.registry), host=cfg.host, port=args.port or cfg.service_port,
                workers=1, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
