import asyncio
from unittest.mock import Mock

import httpx
import pytest

from backend import main


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "jobs", {})
    monkeypatch.setattr(main, "worker", Mock())
    return main.worker


async def upload(data):
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/api/clips", files={"clip": ("test.mp4", data)})


def test_upload_queues_complete_file(worker):
    data = b"x" * (1024 * 1024 + 1)
    response = asyncio.run(upload(data))
    assert response.status_code == 200
    job = main.jobs[response.json()["id"]]
    assert (job["path"] / "upload").read_bytes() == data
    worker.submit.assert_called_once_with(main.run, job)


def test_empty_upload_removes_folder_without_queuing(worker, tmp_path):
    response = asyncio.run(upload(b""))
    assert response.status_code == 400
    assert not list((tmp_path / "data" / "jobs").iterdir())
    assert not main.jobs
    worker.submit.assert_not_called()
