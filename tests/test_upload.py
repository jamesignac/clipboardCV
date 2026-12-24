import asyncio
from unittest.mock import Mock

import httpx
import pytest

from backend import main


def test_web_assets_revalidate_on_reload():
    async def check():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport,base_url="http://testserver") as client:
            for url in ("/", "/style.css?v=2", "/app.js?v=2", "/ui.js?v=2"):
                first = await client.get(url)
                assert first.status_code == 200 and first.headers["cache-control"] == "no-cache"
                cached = await client.get(url,headers={"If-None-Match":first.headers["etag"]})
                assert cached.status_code == 304 and cached.headers["cache-control"] == "no-cache"
    asyncio.run(check())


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


def test_sample_only_serves_generated_assets(tmp_path, worker):
    async def check():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/api/sample/tracks.json")).status_code == 404
            folder = tmp_path / "data/sample"
            folder.mkdir(parents=True)
            (folder / "tracks.json").write_text("{}")
            (folder / "private.txt").write_text("test")
            assert (await client.get("/api/sample/tracks.json")).json() == {}
            # An existing demo can predate a change in the action models.
            cached = '{"frames":[{"players":[],"shot":0,"t":0}],"events":[{"kind":"stale"}]}'
            (folder / "tracks.json").write_text(cached)
            assert (await client.get("/api/sample/tracks.json")).json()["events"] == []
            assert (folder / "tracks.json").read_text() == cached
            assert (await client.get("/api/sample/private.txt")).status_code == 404
    asyncio.run(check())


def test_delete_cancels_queued_job(worker):
    async def check():
        token = (await upload(b"clip")).json()["id"]
        job = main.jobs[token]
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.delete("/api/clips/"+token)).status_code == 200
            assert (await client.get("/api/clips/"+token)).status_code == 404
        assert job["stop"].is_set()
        main.run(job)
        assert job["state"] == "canceled" and not job["path"].exists()
    asyncio.run(check())


def test_review_accepts_unmapped_frames_and_rejects_invalid_data():
    async def check():
        transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
        frame = dict(t=0, shot=0, players=[], matrix=None, mapping="unknown", motion=None)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/review", json={"frames":[frame]})
            assert response.json() == {"frames":[frame], "events":[]}
            player = dict(id=1, team=0, xy=[1,2])
            for bad in [{}, dict(frame, players=[player,player]), dict(frame, handler=9),
                        dict(frame, players=[dict(player, xy=[1])])]:
                assert (await client.post("/api/review", json={"frames":[bad]})).status_code == 422
    asyncio.run(check())
