"""Extend Lab 6 with batch inference in a bounded joblib loky process pool."""
import argparse
import os
from pathlib import Path
from threading import Lock

from fastapi import HTTPException
from joblib import Parallel, cpu_count, delayed, parallel_config
try:
    from joblib.externals.loky.process_executor import TerminatedWorkerError
except ImportError:
    from loky.process_executor import TerminatedWorkerError
import numpy as np

from src.lab4.validator import evaluate
from src.lab6.config import load_config as lab6_config
from src.lab6.service import create_app as create_base_app
from src.lab7.config import BatchRequest, BatchResponse, CONFIG, ROOT, load_config


def available_workers(cfg):
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(cfg.max_workers, cpu_count(), affinity))


def chunk_predict(model, params, requests):
    """Vectorize a bounded work chunk; keep order and the same validator as Lab 6."""
    x = np.array([r.features.vector() for r in requests], dtype=np.float64)
    probs = model.probability(x)
    assessment = evaluate(x, {**params, "confidence_threshold": np.array(model.confidence_threshold)}, probs, model.threshold)
    results = []
    for i, req in enumerate(requests):
        reasons = []
        if assessment["distance_refusal"][i]:
            reasons.append("distance")
        if assessment["confidence_refusal"][i]:
            reasons.append("confidence")
        p = float(probs[i])
        results.append({"request_id": req.request_id, "version": model.version, "model_sha256": model.sha256,
                        "probability": p, "threshold": model.threshold,
                        "prediction": int(p >= model.threshold) if not reasons else None, "accepted": not reasons,
                        "reasons": reasons, "distance": float(assessment["distance"][i]),
                        "confidence": float(assessment["confidence"][i])})
    return os.getpid(), results


def stop_test_worker(marker, parent):
    """Fault injection, reachable only from the explicitly enabled local test route."""
    pid = os.getpid()
    if pid == parent:
        raise RuntimeError("Refusing to stop the service process")
    with Path(marker).open("w", encoding="utf-8") as f:
        f.write(str(pid))
        f.flush()
        os.fsync(f.fileno())
    os._exit(77)


class BatchEngine:
    def __init__(self, cfg, state):
        self.cfg, self.state = cfg, state
        self.limit = available_workers(cfg)
        self.lock = Lock()

    def predict(self, request, fault_marker=None):
        workers = request.workers
        if workers > self.limit:
            raise HTTPException(status_code=422, detail=f"workers must not exceed {self.limit} available workers")
        model = self.state.registry.snapshot()
        params = self.state.params
        size = self.cfg.worker_chunk_size
        chunks = [request.requests[i:i+size] for i in range(0, len(request.requests), size)]
        fallback = False
        reason = None
        with self.lock:
            # loky reuses workers; calls are serialized to avoid nested pool replacement.
            try:
                jobs = [delayed(chunk_predict)(model, params, c) for c in chunks]
                if fault_marker is not None:
                    if workers < 2:
                        raise HTTPException(status_code=422, detail="Fault test requires at least two workers")
                    jobs.insert(0, delayed(stop_test_worker)(str(fault_marker), os.getpid()))
                with parallel_config(backend="loky", inner_max_num_threads=1):
                    outputs = Parallel(n_jobs=workers, batch_size=1)(jobs)
                if fault_marker is not None:
                    raise RuntimeError("Expected worker termination did not occur")
            except TerminatedWorkerError:
                # The executor is broken; recompute the pure, side-effect-free batch once.
                outputs = [chunk_predict(model, params, c) for c in chunks]
                fallback, reason = True, "worker_terminated"
        results = [r for _, rr in outputs for r in rr]
        for result in results:
            self.state.metrics.prediction(result)
        return {"version": model.version, "workers": workers,
                "worker_pids": sorted({pid for pid, _ in outputs}), "fallback": fallback,
                "fallback_reason": reason, "results": results}


def create_app(cfg, service_cfg, registry_path, fault_marker=None):
    app = create_base_app(service_cfg, registry_path)
    app.title = "Wine Quality parallel service"
    engine = BatchEngine(cfg, app.state.service)
    app.state.batch_engine = engine

    @app.get("/batch/info")
    def info():
        return {"backend": "loky", "available_workers": engine.limit, "service_pid": os.getpid(),
                "chunk_size": cfg.worker_chunk_size}

    @app.post("/predict/batch", response_model=BatchResponse)
    def batch(req: BatchRequest):
        return engine.predict(req)

    if fault_marker is not None:
        @app.post("/internal/stop-worker", response_model=BatchResponse)
        def fault(req: BatchRequest):
            return engine.predict(req, fault_marker)

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--port", type=int)
    parser.add_argument("--registry", type=Path, default=ROOT / "data/service/lab7/registry.json")
    parser.add_argument("--fault-marker", type=Path, help="Enable local fault test route; never use in production")
    args = parser.parse_args()
    scfg = lab6_config()
    uvicorn.run(create_app(load_config(args.config), scfg, args.registry, args.fault_marker), host=scfg.host,
                port=args.port or scfg.service_port, workers=1, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
