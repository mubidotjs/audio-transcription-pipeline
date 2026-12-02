"""Run the offline HTTP acceptance suite with the local private fixtures."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import wave
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, sleep

import httpx

from app.config import MODEL_ID, PROJECT_ROOT, SAMPLE_RATE
from app.services.audio import decode_audio

UPLOAD = "/v1/transcriptions"
AUDIO = PROJECT_ROOT / "artifacts/audio"
RESULTS = PROJECT_ROOT / "artifacts/results"


def write_wav(path: Path, pcm: bytes) -> Path:
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    return path


def prepare_audio() -> tuple[Path, Path, Path, Path]:
    generated = AUDIO / "generated"
    generated.mkdir(exist_ok=True)
    with (AUDIO / "sample.wav").open("rb") as sample:
        decoded = decode_audio(sample, 300)
    pcm = (decoded.samples * 32768).astype("<i2").tobytes()
    return (
        write_wav(generated / "long.wav", pcm * 3),
        write_wav(generated / "silence.wav", b"\0" * (2 * SAMPLE_RATE * 3)),
        write_wav(generated / "duration-limit.wav", b"\0" * (2 * SAMPLE_RATE * 300)),
        write_wav(generated / "over-duration.wav", b"\0" * (2 * (SAMPLE_RATE * 300 + 1))),
    )


def new_client(url: str) -> httpx.Client:
    return httpx.Client(base_url=url, timeout=240, trust_env=False)


@contextmanager
def running_server() -> Iterator[tuple[str, int]]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    environment = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    for name in ("ATP_MAX_AUDIO_BYTES", "ATP_MAX_REQUEST_BYTES", "ATP_MAX_DURATION_SECONDS"):
        environment.pop(name, None)
    args = [
        sys.executable,
        "-B",
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--no-access-log",
    ]
    url = f"http://127.0.0.1:{port}"
    with (
        tempfile.TemporaryFile(mode="w+") as log,
        subprocess.Popen(
            args,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log,
            stderr=log,
        ) as server,
    ):
        try:
            with new_client(url) as client:
                deadline = perf_counter() + 30
                while True:
                    assert server.poll() is None, "Server exited during startup"
                    try:
                        response = client.get("/health")
                        if response.status_code == 200:
                            assert response.json() == {"status": "ok", "model": MODEL_ID}
                            break
                    except httpx.ConnectError:
                        pass
                    assert perf_counter() < deadline, "Offline startup timed out"
                    sleep(0.1)
            yield url, server.pid
        except Exception:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def upload(client: httpx.Client, path: Path) -> httpx.Response:
    with path.open("rb") as file:
        return client.post(UPLOAD, files={"file": (path.name, file)})


def transcript_metrics(response: httpx.Response, *, speech: bool) -> dict:
    assert response.status_code == 200, response.status_code
    payload = response.json()
    assert set(payload) == {
        "model",
        "duration_seconds",
        "processing_seconds",
        "text",
        "language",
        "language_probability",
        "segments",
    }
    assert payload["model"] == MODEL_ID
    duration = payload["duration_seconds"]
    latency = payload["processing_seconds"]
    assert duration > 0 and latency > 0
    last_end = 0.0
    timestamps = []
    for segment in payload["segments"]:
        start, end = segment["start_seconds"], segment["end_seconds"]
        assert last_end <= start < end <= duration
        assert segment["text"].strip()
        timestamps.append([start, end])
        last_end = end
    if speech:
        assert len(payload["text"].split()) >= 5 and timestamps
        assert payload["language"] and 0 <= payload["language_probability"] <= 1
    else:
        assert payload["segments"] == [] and payload["text"] == ""
        assert payload["language"] is None and payload["language_probability"] is None
    return {
        "status": response.status_code,
        "duration_seconds": duration,
        "processing_seconds": round(latency, 3),
        "real_time_factor": round(latency / duration, 3),
        "segment_count": len(timestamps),
        "segment_times_seconds": timestamps,
        "timestamps_valid": True,
    }


def process_memory(pid: int) -> dict[str, int]:
    quantities = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in {"VmRSS", "VmHWM"}:
            quantities[name] = int(value.split()[0])
    return quantities


def measure_long_upload(url: str, pid: int, long_file: Path, client: httpx.Client) -> tuple:
    def transcribe_long_file() -> httpx.Response:
        with new_client(url) as worker:
            return upload(worker, long_file)

    baseline = process_memory(pid)
    peak_rss = baseline["VmRSS"]
    overload = None
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        long_request = pool.submit(transcribe_long_file)
        while not long_request.done():
            peak_rss = max(peak_rss, process_memory(pid)["VmRSS"])
            if overload is None and perf_counter() - started >= 0.75:
                probe = client.post(UPLOAD, files={"file": ("probe.wav", b"probe")}, timeout=2)
                if probe.status_code == 503:
                    assert probe.headers["Retry-After"] == "1"
                    assert probe.json()["error"]["code"] == "capacity_exhausted"
                    health_started = perf_counter()
                    health = client.get("/health", timeout=2)
                    health_seconds = perf_counter() - health_started
                    assert health.status_code == 200 and not long_request.done()
                    overload = {
                        "status": probe.status_code,
                        "retry_after_seconds": 1,
                        "health_status_during_long_request": health.status_code,
                        "health_round_trip_seconds": round(health_seconds, 4),
                    }
                else:
                    assert probe.status_code == 422
            sleep(0.05)
        metrics = transcript_metrics(long_request.result(), speech=True)

    after = process_memory(pid)
    assert overload is not None, "No simultaneous request exercised the admission limit"
    memory = {
        "method": "Linux /proc/PID/status for the Uvicorn process, with VmRSS sampled every ~50 ms",
        "rss_before_kib": baseline["VmRSS"],
        "sampled_peak_rss_kib": max(peak_rss, after["VmRSS"]),
        "rss_after_kib": after["VmRSS"],
        "process_high_water_before_kib": baseline["VmHWM"],
        "process_high_water_after_kib": after["VmHWM"],
    }
    return metrics, memory, overload


def assert_rejected(response: httpx.Response, status: int, code: str) -> None:
    assert response.status_code == status, (response.status_code, code)
    assert response.json()["error"]["code"] == code


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=RESULTS / "m3-acceptance.json")
    args = cli.parse_args()
    original = RESULTS / "format-smoke-test.json"
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    long_file, silence_file, boundary_file, overlong_file = prepare_audio()
    report: dict = {
        "recorded_utc": datetime.now(UTC).isoformat(),
        "offline": True,
        "m1_sha256": before,
        "formats": {},
    }
    with running_server() as (url, pid), new_client(url) as client:
        assert client.get("/docs").status_code == 200
        for ext in ("wav", "mp3", "m4a"):
            metrics = transcript_metrics(upload(client, AUDIO / f"sample.{ext}"), speech=True)
            assert abs(metrics["duration_seconds"] - 20.096) < 0.02
            report["formats"][ext] = metrics
            print(ext, metrics, flush=True)

        long_metrics, memory, overload = measure_long_upload(url, pid, long_file, client)
        assert abs(long_metrics["duration_seconds"] - 60.288) < 0.02
        report.update(long_audio=long_metrics, memory=memory, overload=overload)
        print("long", long_metrics, memory, overload, flush=True)

        boundary = transcript_metrics(upload(client, boundary_file), speech=False)
        assert boundary["duration_seconds"] == 300
        report["duration_limit"] = boundary

        started = perf_counter()
        overlong = upload(client, overlong_file)
        round_trip = perf_counter() - started
        assert_rejected(overlong, 413, "audio_too_long")
        report["over_duration"] = {
            "status": overlong.status_code,
            "code": "audio_too_long",
            "input_seconds": 300 + 1 / SAMPLE_RATE,
            "round_trip_seconds": round(round_trip, 3),
        }

        invalid = client.post(UPLOAD, files={"file": ("invalid.wav", b"invalid" * 175_000)})
        assert_rejected(invalid, 422, "invalid_audio")
        truncated = (AUDIO / "sample.wav").read_bytes()[:-2]
        partial = client.post(UPLOAD, files={"file": ("truncated.wav", truncated)})
        assert_rejected(partial, 422, "invalid_audio")
        silence = transcript_metrics(upload(client, silence_file), speech=False)
        assert silence["duration_seconds"] == 3
        report["recovery"] = {
            "malformed_audio": invalid.status_code,
            "truncated_audio": partial.status_code,
            "subsequent_silence": silence,
        }
        assert client.get("/health").status_code == 200

    assert hashlib.sha256(original.read_bytes()).hexdigest() == before
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
