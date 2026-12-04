"""
Process-level tests of the entry points.

Starts the orchestrator and a worker as separate processes, exactly as
the command line does, Covers
registration through heartbeats, loading and generating over HTTP,
crash detection and recovery, and graceful shutdown.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.helpers import free_port

REPO = Path(__file__).resolve().parent.parent.parent


class Proc:
    """
    A child process with its log captured to a file.

    Parameters
    ----------
    args : list[str]
        Module and arguments after "python -m".
    log : pathlib.Path
        Log file.
    """

    def __init__(self, args, log):
        self.log = log
        self._fh = open(log, "wb")  # noqa: SIM115
        env = {**os.environ, "PYTHONPATH": str(REPO), "PISSM_THREADS": "2"}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", *args],
            cwd=REPO,
            env=env,
            stdout=self._fh,
            stderr=subprocess.STDOUT,
        )

    def output(self):
        """
        The process's log so far.

        Returns
        -------
        str
            Captured output.
        """
        self._fh.flush()
        return self.log.read_text(errors="replace")

    def stop(self, sig=signal.SIGTERM, timeout=20):
        """
        Signal the process and wait for it to exit.

        Parameters
        ----------
        sig : int
            Signal to send.
        timeout : float
            Seconds to wait.

        Returns
        -------
        int
            The exit code.
        """
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = self.proc.wait()
        self._fh.close()
        return code


class Processes:
    """
    An orchestrator process, a worker process, and an HTTP client.

    Parameters
    ----------
    tmp : pathlib.Path
        Scratch directory for logs.
    """

    def __init__(self, tmp):
        self.tmp = tmp
        self.grpc_port = free_port()
        self.http_port = free_port()
        self.worker_port = free_port()
        self.orch = Proc(
            [
                "orchestrator.server",
                "--port",
                str(self.grpc_port),
                "--http-port",
                str(self.http_port),
                "--http-host",
                "127.0.0.1",
                "--bind",
                "127.0.0.1",
                "--callback-host",
                "127.0.0.1",
                "--heartbeat-interval",
                "0.5",
            ],
            tmp / "orch.log",
        )
        self.worker = None
        self.extra_workers = []
        self.http = httpx.Client(
            base_url=f"http://127.0.0.1:{self.http_port}",
            timeout=60,
        )

    def start_worker(self, *extra):
        """
        Start (or restart) the worker process.

        Parameters
        ----------
        *extra
            Additional command line arguments.

        Returns
        -------
        Proc
            The worker process.
        """
        self.worker = Proc(
            [
                "worker.daemon",
                "--orchestrator",
                f"127.0.0.1:{self.grpc_port}",
                "--node-id",
                "w0",
                "--inference-port",
                str(self.worker_port),
                "--ip",
                "127.0.0.1",
                "--bind",
                "127.0.0.1",
                "--heartbeat-interval",
                "0.5",
                "--threads",
                "2",
                *extra,
            ],
            self.tmp / f"worker-{time.monotonic_ns()}.log",
        )
        return self.worker

    def start_extra_worker(self, node_id, *extra):
        """
        Start another worker process.

        Parameters
        ----------
        node_id : str
            The worker's node id.
        *extra
            Additional command line arguments.

        Returns
        -------
        Proc
            The worker process.
        """
        proc = Proc(
            [
                "worker.daemon",
                "--orchestrator",
                f"127.0.0.1:{self.grpc_port}",
                "--node-id",
                node_id,
                "--inference-port",
                str(free_port()),
                "--ip",
                "127.0.0.1",
                "--bind",
                "127.0.0.1",
                "--heartbeat-interval",
                "0.5",
                "--threads",
                "2",
                *extra,
            ],
            self.tmp / f"worker-{node_id}.log",
        )
        self.extra_workers.append(proc)
        return proc

    def wait_for(self, predicate, timeout=40, what="condition"):
        """
        Poll until a condition holds.

        Parameters
        ----------
        predicate : callable
            Returns a truthy value when satisfied.
        timeout : float
            Seconds to wait.
        what : str
            Description for the failure message.

        Raises
        ------
        AssertionError
            If the condition does not hold in time.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if predicate():
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise AssertionError(
            f"timed out waiting for {what}\\n--- orchestrator ---\\n{self.orch.output()[-2000:]}"
            f"\\n--- worker ---\\n{self.worker.output()[-2000:] if self.worker else ''}"
        )

    def node_status(self):
        """
        The worker's status as the orchestrator sees it.

        Returns
        -------
        str or None
            Status string, or None if the node is unknown.
        """
        nodes = self.http.get("/nodes").json()
        return nodes[0]["status"] if nodes else None

    def close(self):
        """
        Stop every process.
        """
        self.http.close()
        for proc in self.extra_workers:
            proc.stop(signal.SIGKILL, 5)
        if self.worker:
            self.worker.stop(signal.SIGKILL, 5)
        self.orch.stop(signal.SIGKILL, 5)


@pytest.fixture
def processes(tmp_path):
    """
    A running orchestrator and worker with a registered, loaded model.
    """
    d = Processes(tmp_path)
    d.wait_for(
        lambda: d.http.get("/health/live").status_code == 200, what="orchestrator"
    )
    d.start_worker()
    d.wait_for(lambda: d.node_status() == "available", what="worker registration")
    yield d
    d.close()


def register_and_load(d, path):
    """
    Register the tiny model and wait until it is ready.

    Parameters
    ----------
    d : Processes
        The processes.
    path : pathlib.Path
        Checkpoint directory.
    """
    manifest = f"name: tiny\ncheckpoint: {path}\nmax_context: 128\nquant: q8\n"
    assert d.http.post("/models", json={"manifest_yaml": manifest}).status_code == 201
    d.http.post("/models/tiny/load")
    d.wait_for(
        lambda: d.http.get("/models/tiny/status").json()["status"] != "loading",
        what="load",
    )
    assert (
        d.http.get("/models/tiny/status").json()["status"] == "ready"
    ), d.worker.output()[-1500:]


class TestEntryPoints:
    """
    A cluster running as separate processes.
    """

    def test_worker_registers_and_model_generates(self, processes, mamba_dir):
        """
        The worker joins, loads a model, and generates over HTTP.
        """
        register_and_load(processes, mamba_dir)

        body = processes.http.post(
            "/infer", json={"model_name": "tiny", "input": "hello", "max_new_tokens": 6}
        ).json()

        assert body["num_tokens"] == 6 and body["num_nodes"] == 1
        topology = processes.http.get("/topology").json()
        assert topology["assignments"][0]["node_id"] == "w0"

    def test_streaming_over_http(self, processes, mamba_dir):
        """
        NDJSON streaming works across processes.
        """
        register_and_load(processes, mamba_dir)
        lines = []
        with processes.http.stream(
            "POST",
            "/infer",
            json={
                "model_name": "tiny",
                "input": "hello",
                "max_new_tokens": 5,
                "stream": True,
            },
        ) as resp:
            lines = [json.loads(x) for x in resp.iter_lines()]

        assert lines[-1]["done"] and lines[-1]["num_tokens"] == 5

    def test_crash_is_detected_and_node_rejoins(self, processes, mamba_dir):
        """
        A killed worker is marked unavailable, generation fails fast, and a
        restarted worker rejoins and serves again after the model is reloaded.
        """
        register_and_load(processes, mamba_dir)
        processes.worker.stop(signal.SIGKILL, 5)
        processes.wait_for(
            lambda: processes.node_status() == "unavailable", what="crash detection"
        )

        failed = processes.http.post(
            "/infer", json={"model_name": "tiny", "input": "hello"}
        )
        assert failed.status_code in (502, 504, 503)

        processes.start_worker()
        processes.wait_for(
            lambda: processes.node_status() == "available", what="rejoin"
        )
        assert processes.http.post("/models/tiny/redistribute").status_code == 200
        processes.wait_for(
            lambda: processes.http.get("/models/tiny/status").json()["status"]
            == "ready",
            what="reload",
        )
        ok = processes.http.post(
            "/infer", json={"model_name": "tiny", "input": "hello", "max_new_tokens": 3}
        )

        assert ok.status_code == 200

    def test_two_workers_serve_a_split_model(self, tmp_path, checkpoint_factory):
        """
        A model that does not fit one worker's budget is split across two processes, and
        repeating a prompt through the prefix cache gives the same text.
        """
        path = checkpoint_factory("llama-135m")
        d = Processes(tmp_path)
        try:
            d.wait_for(
                lambda: d.http.get("/health/live").status_code == 200,
                what="orchestrator",
            )
            d.start_worker("--memory-budget-mb", "150")
            d.start_extra_worker("w1", "--memory-budget-mb", "150")
            d.wait_for(
                lambda: len(
                    [
                        n
                        for n in d.http.get("/nodes").json()
                        if n["status"] == "available"
                    ]
                )
                == 2,
                what="both workers",
            )
            manifest = f"name: big\ncheckpoint: {path}\nmax_context: 256\nquant: q8\n"
            assert (
                d.http.post("/models", json={"manifest_yaml": manifest}).status_code
                == 201
            )
            d.http.post("/models/big/load")
            d.wait_for(
                lambda: d.http.get("/models/big/status").json()["status"] != "loading",
                timeout=120,
                what="load",
            )
            status = d.http.get("/models/big/status").json()

            assert status["status"] == "ready", status
            assert status["num_nodes"] == 2
            body = {
                "model_name": "big",
                "input": "hello pipeline " * 10,
                "max_new_tokens": 8,
            }
            first = d.http.post("/infer", json=body).json()
            again = d.http.post("/infer", json=body).json()
            plain = d.http.post("/infer", json={**body, "prefix_cache": False}).json()

            assert "num_nodes" in first, first
            assert first["num_nodes"] == 2
            assert first["output"] == again["output"] == plain["output"]
        finally:
            d.close()

    def test_graceful_shutdown(self, processes, mamba_dir):
        """
        SIGTERM stops the worker and orchestrator cleanly with exit code 0.
        """
        register_and_load(processes, mamba_dir)

        assert processes.worker.stop(signal.SIGTERM) == 0
        assert processes.orch.stop(signal.SIGTERM) == 0
