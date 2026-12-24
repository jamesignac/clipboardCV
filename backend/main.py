import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .actions import infer
from .continuity import project_missing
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


@app.get('/api/sample/{asset}')
def sample(asset: str):
    folder = ROOT / 'data' / 'sample'
    if asset not in ('film.mp4', 'tracks.json') or not (folder/asset).is_file():
        raise HTTPException(404, 'Run python -m tools.sample to prepare the local example.')
    if asset == 'tracks.json':
        # Keep the demo in sync with review after an action-only model update.
        doc = json.loads((folder/asset).read_text())
        if doc.get('frames'):
            doc['events'] = infer(doc['frames'])
            project_missing(doc['frames'])
        return JSONResponse(doc, headers={'Cache-Control': 'no-store'})
    return FileResponse(folder/asset, headers={'Cache-Control': 'no-store'})


@app.delete('/api/clips/{token}')
def remove(token:str):
    job=lookup(token)
    job['stop'].set()
    if job['state']!='working':
        shutil.rmtree(job['path'],ignore_errors=True)
    jobs.pop(token,None)
    return {'removed':True}


Point = tuple[FiniteFloat, FiniteFloat]
Row = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Matrix = tuple[Row, Row, Row]


class Player(BaseModel):
    model_config = ConfigDict(extra='allow')
    id: PositiveInt
    team: Literal[0, 1]
    xy: Point | None
    box: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    estimated: bool = False


class Frame(BaseModel):
    model_config = ConfigDict(extra='allow')
    t: FiniteFloat = Field(ge=0)
    shot: int
    players: list[Player] = Field(max_length=10)
    handler: PositiveInt | None = None
    ball: Point | None = None
    rim_ball: Row | None = None
    mapping: str = 'unknown'
    matrix: Matrix | None = None
    motion: Matrix | None = None

    @model_validator(mode='after')
    def check_tracks(self):
        ids = {p.id for p in self.players}
        if len(ids) != len(self.players) or (self.handler is not None and self.handler not in ids):
            raise ValueError('Each track must be unique and the handler must be present.')
        return self


class Review(BaseModel):
    frames: list[Frame] = Field(min_length=1,max_length=480)
    offense: int | None = Field(default=None,ge=0,le=1)
    basket: Literal['left', 'right'] | None = None
    at: int | None = None
    image: list[Point] = []
    court: list[Point] = []


@app.post('/api/review')
def review(data:Review):
    frames = [f.model_dump(mode='json', exclude_unset=True) for f in data.frames]
    if any(a['t'] >= b['t'] for a,b in zip(frames, frames[1:])):
        raise HTTPException(422, 'Frame times must increase.')
    if data.at is not None:
        if not 0<=data.at<len(frames) or len(data.image)!=len(data.court):
            raise HTTPException(422,'Check the frame and point pairs.')
        try:
            reanchor(frames,data.at,data.image,data.court)
        except ValueError as e:
            raise HTTPException(422,str(e))
    project_missing(frames)
    return dict(frames=frames,events=infer(frames,data.offense,data.basket))


class WebFiles(StaticFiles):
    async def get_response(self, path, scope):
        # Revalidate HTML, styles and modules together. Unchanged assets keep their ETags.
        response = await super().get_response(path, scope)
        response.headers['Cache-Control'] = 'no-cache'
        return response


app.mount('/',WebFiles(directory=ROOT/'web',html=True),name='web')
