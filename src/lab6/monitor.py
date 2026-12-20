"""Independent HTTP monitoring service: poll model service, log JSONL and plot."""
import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from threading import Lock

import httpx
from fastapi import FastAPI
from fastapi.responses import Response

from src.lab6.config import CONFIG, ROOT, load_config


def create_app(service_url, interval, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = Lock()
    records = []

    async def poll():
        async with httpx.AsyncClient(base_url=service_url, timeout=3, trust_env=False) as client:
            while True:
                record = {"timestamp": datetime.now(timezone.utc).isoformat()}
                try:
                    health, metrics, models = await asyncio.gather(
                        client.get("/health"), client.get("/metrics"), client.get("/models"))
                    for response in (health, metrics, models):
                        response.raise_for_status()
                    h, m, r = health.json(), metrics.json(), models.json()
                    record.update(status=h["status"], active=h["active"], sequence=r["sequence"],
                                  versions={k: v["status"] for k, v in r["versions"].items()},
                                  predictions=m["predictions"], accepted=m["accepted"], refused=m["refused"],
                                  http_4xx=m["http_4xx"], http_5xx=m["http_5xx"], p95_ms=m["latency_ms"]["p95"])
                except (httpx.HTTPError, KeyError, ValueError) as exc:
                    record.update(status="down", error=str(exc))
                with lock:
                    records.append(record)
                    if len(records) > 10000:
                        records.pop(0)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                await asyncio.sleep(interval)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(poll())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Wine Quality monitoring", lifespan=lifespan)

    @app.get("/health")
    def health():
        with lock:
            return {"status": "ok", "target_status": records[-1]["status"] if records else "starting"}

    @app.get("/metrics")
    def metrics():
        with lock:
            return {"samples": len(records), "latest": dict(records[-1]) if records else None}

    @app.get("/plot")
    def plot():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with lock:
            rr = [dict(r) for r in records]
        start = datetime.fromisoformat(rr[0]["timestamp"]) if rr else datetime.now(timezone.utc)
        successful = [r for r in rr if r["status"] == "ok"]
        x = [(datetime.fromisoformat(r["timestamp"]) - start).total_seconds() for r in successful]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 6))
        axes[0].plot(x, [r["predictions"] for r in successful], label="Predictions")
        axes[0].plot(x, [r["refused"] for r in successful], label="Refused")
        axes[0].legend()
        axes[0].set_ylabel("Count")
        axes[1].plot(x, [r["p95_ms"] for r in successful], color="tab:green")
        axes[1].set_ylabel("p95, ms")
        axes[2].step(x, [int(r["active"] == "dl-v1") for r in successful], where="post")
        axes[2].set_yticks([0, 1], ["ML", "DL"])
        axes[2].set_ylabel("Active")
        axes[2].set_xlabel("Seconds since monitor start")
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.tight_layout()
        stream = io.BytesIO()
        fig.savefig(stream, format="png", dpi=130)
        plt.close(fig)
        return Response(stream.getvalue(), media_type="image/png")

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--port", type=int)
    parser.add_argument("--service-url")
    parser.add_argument("--log", type=Path, default=ROOT / "data/service/lab6/monitor.jsonl")
    args = parser.parse_args()
    cfg = load_config(args.config)
    app = create_app(args.service_url or f"http://{cfg.host}:{cfg.service_port}",
                     cfg.monitor_interval_seconds, args.log)
    uvicorn.run(app, host=cfg.host, port=args.port or cfg.monitor_port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
