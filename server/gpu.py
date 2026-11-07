"""Submitting jobs to the GPU workers (hosting plan, sections 5 and 6).

A job carries only the run id and its one-time token; the worker fetches everything else
from /worker/start. RunPod's queue is a safety net; the `runs` table is the real queue.
"""
from __future__ import annotations

import threading

import httpx


class RunPod:
    def __init__(self, api_key: str, endpoint_id: str, client: httpx.Client | None = None):
        if not (api_key and endpoint_id):
            raise RuntimeError("RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID are needed")
        self.base = f"https://api.runpod.ai/v2/{endpoint_id}"
        self.http = client or httpx.Client(timeout=30, headers={"Authorization": f"Bearer {api_key}"})

    def submit(self, run_id: str, token: str) -> str:
        r = self.http.post(f"{self.base}/run", json={"input": {"run_id": run_id, "job_token": token}})
        r.raise_for_status()
        return r.json()["id"]

    def cancel(self, job_id: str) -> None:
        """Only the watchdog cancels a job: it kills the run and loses its best model."""
        self.http.post(f"{self.base}/cancel/{job_id}").raise_for_status()

    def status(self, job_id: str) -> tuple[str, str]:
        """RunPod's state for a job (IN_QUEUE, IN_PROGRESS, COMPLETED, FAILED, CANCELLED,
        TIMED_OUT) and its error text, if any."""
        r = self.http.get(f"{self.base}/status/{job_id}")
        r.raise_for_status()
        j = r.json()
        return str(j.get("status") or ""), str(j.get("error") or "")[:300]


class InProcess:
    """Runs the real worker (distill.worker.run_job) in a thread against this API, for local
    development and end-to-end tests. Needs the API reachable at api_url over HTTP."""

    def __init__(self, api_url: str):
        self.api_url = api_url
        self.jobs: dict[str, threading.Thread] = {}
        self.results: dict[str, dict] = {}
        self.cancelled: list[str] = []

    def submit(self, run_id: str, token: str) -> str:
        from distill.worker import run_job
        job_id = f"local-{run_id}"

        def go():
            self.results[job_id] = run_job(dict(run_id=run_id, job_token=token, api_url=self.api_url))
        t = threading.Thread(target=go, daemon=True, name=job_id)
        self.jobs[job_id] = t
        t.start()
        return job_id

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)  # the thread can't be killed; it reports to a run that has moved on

    def status(self, job_id: str) -> tuple[str, str]:
        t = self.jobs.get(job_id)
        return ("IN_PROGRESS" if t is None or t.is_alive() else "COMPLETED"), ""


class Recorder:
    """Records submissions without running anything; tests drive the worker calls by hand."""

    def __init__(self, fail: bool = False):
        self.submitted: list[tuple[str, str]] = []
        self.cancelled: list[str] = []
        self.fail = fail
        self.states: dict[str, tuple[str, str]] = {}  # tests set a job's RunPod state here

    def status(self, job_id: str) -> tuple[str, str]:
        return self.states.get(job_id, ("IN_PROGRESS", ""))

    def submit(self, run_id: str, token: str) -> str:
        if self.fail:
            raise RuntimeError("RunPod said no")
        self.submitted.append((run_id, token))
        return f"job-{len(self.submitted)}"

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)


def from_settings(s):
    if s.gpu == "fake":
        return InProcess(s.public_url)
    return RunPod(s.runpod_api_key, s.runpod_endpoint_id)
