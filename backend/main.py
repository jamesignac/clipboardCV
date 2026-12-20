import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .actions import infer
from .court import reanchor
from .detector import ROOT
from .pipeline import analyze

app = FastAPI(title='Highlight Clipboard')
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost','127.0.0.1','testserver'])
jobs={}
worker=ThreadPoolExecutor(max_workers=1)


def run(job):
    try:
        analyze(job['path'],lambda value:job.update(progress=value),job['stop'])
        job.update(progress=100,state='ready')
    except InterruptedError:
        job.update(state='canceled')
    except Exception as error:
        job.update(state='error',message=str(error) if isinstance(error,ValueError) else 'Processing failed. Check the server log and model checksums.')
        import traceback
        traceback.print_exc()
    finally:
        (job['path']/'upload').unlink(missing_ok=True)
        if job['stop'].is_set():
            shutil.rmtree(job['path'],ignore_errors=True)


def lookup(token):
    if token not in jobs:
        raise HTTPException(404,'Analysis not found')
    return jobs[token]


@app.post('/api/clips')
async def upload(clip: UploadFile=File()):
    token=uuid.uuid4().hex
    folder=ROOT/'data'/'jobs'/token
    folder.mkdir(parents=True)
    try:
        with (folder/'upload').open('wb') as dest:
            while block:=await clip.read(1024*1024):
                if dest.tell()+len(block)>250*1024**2:
                    raise HTTPException(413,'Choose a file under 250 MB.')
                dest.write(block)
            if dest.tell()==0:
                raise HTTPException(400,'File is empty.')
    except BaseException:
        shutil.rmtree(folder,ignore_errors=True)
        raise
    jobs[token]=dict(path=folder,stop=threading.Event(),progress=0,state='working')
    worker.submit(run,jobs[token])
    return {'id':token}


@app.get('/api/clips/{token}')
def status(token:str):
    job=lookup(token)
    return {k:v for k,v in job.items() if k not in ('path','stop')}


@app.get('/api/clips/{token}/{asset}')
def fetch(token:str,asset:str):
    job=lookup(token)
    if asset not in ('film.mp4','tracks.json') or job['state']!='ready':
        raise HTTPException(404,'File unavailable')
    return FileResponse(job['path']/asset)


@app.delete('/api/clips/{token}')
def remove(token:str):
    job=lookup(token)
    job['stop'].set()
    if job['state']!='working':
        shutil.rmtree(job['path'],ignore_errors=True)
    jobs.pop(token,None)
    return {'removed':True}


class Review(BaseModel):
    frames: list[dict] = Field(min_length=1,max_length=480)
    offense: int | None = Field(default=None,ge=0,le=1)
    basket: str | None = None
    at: int | None = None
    image: list[tuple[float,float]] = []
    court: list[tuple[float,float]] = []


@app.post('/api/review')
def review(data:Review):
    if data.at is not None:
        if not 0<=data.at<len(data.frames) or len(data.image)!=len(data.court):
            raise HTTPException(422,'Check the frame and point pairs.')
        try:
            reanchor(data.frames,data.at,data.image,data.court)
        except ValueError as e:
            raise HTTPException(422,str(e))
    return dict(frames=data.frames,events=infer(data.frames,data.offense,data.basket))


app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='web')
