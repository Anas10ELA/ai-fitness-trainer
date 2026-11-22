"""Local upload-first review app. Run one Uvicorn worker on loopback only."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit, unquote
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from offline_analysis.reference_library import LIBRARY, catalogue, select_reference
from offline_analysis.rep_assessment import add_repetition_assessments

from server.review_store import (ROOT, REVIEWS, MAX_BYTES, MAX_SECONDS, MAX_STORAGE,
                                 TERMINAL, job_path, read_status, write_status)


# Squat was removed from uploads (2026-11-22, owner's decision): its form check failed its
# evaluation and its counting was never validated. The squat code stays for the record.
EXERCISES = ('pullup', 'pushup')


def create_app(storage=REVIEWS, worker_module='scripts.review_uploaded_video', reference_root=LIBRARY):
    storage = Path(storage).resolve()
    reference_root = Path(reference_root).resolve()
    tasks, processes = {}, {}
    lock = asyncio.Lock()
    reserved = set()

    @asynccontextmanager
    async def lifespan(app):
        storage.mkdir(parents=True, exist_ok=True)
        for folder in storage.iterdir():
            if folder.is_dir() and (folder/'status.json').exists():
                data = read_status(folder)
                if data.get('status') not in TERMINAL:
                    write_status(folder, status='failed', stage='interrupted',
                                 error='The local server stopped. Please submit this video again.')
        yield
        for process in list(processes.values()):
            if process.returncode is None:
                process.terminate()
        if tasks:
            await asyncio.gather(*list(tasks.values()), return_exceptions=True)

    app = FastAPI(title='Motion Review - local prototype', lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', 'testserver'])

    @app.middleware('http')
    async def local_origin(request, call_next):
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.headers.get('host'):
            return JSONResponse({'detail': 'Cross-origin requests are disabled.'}, status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Cache-Control'] = 'no-store'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; "
            "media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'"
        )
        return response

    def existing(identifier):
        try:
            path = job_path(storage, identifier)
        except ValueError:
            raise HTTPException(404, 'Review not found')
        if not (path/'status.json').exists():
            raise HTTPException(404, 'Review not found')
        return path

    async def supervise(identifier):
        folder = job_path(storage, identifier)
        try:
            with (folder/'worker.log').open('wb') as log:
                process = await asyncio.create_subprocess_exec(
                    sys.executable, '-u', '-m', worker_module, '--job-dir', str(folder),
                    cwd=str(ROOT), stdout=log, stderr=log)
                processes[identifier] = process
                try:
                    await asyncio.wait_for(process.wait(), timeout=1200)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
                    write_status(folder, status='failed', stage='timeout',
                                 error='Processing exceeded the local time limit. Try a shorter clip.')
                data = read_status(folder)
                if data.get('status') not in TERMINAL:
                    write_status(folder, status='failed', stage='failed',
                                 error='Processing stopped. Try another clip; details are in the local worker log.')
        except Exception:
            write_status(folder, status='failed', stage='failed', error='Could not start the video review worker.')
        finally:
            processes.pop(identifier, None)
            reserved.discard(identifier)
            tasks.pop(identifier, None)

    @app.get('/')
    def home():
        return FileResponse(ROOT/'server/web/index.html')

    @app.get('/api/health')
    def health():
        return dict(status='ok', mode='local_prototype', exercise='pullup', exercises=list(EXERCISES),
                    max_bytes=MAX_BYTES, max_seconds=MAX_SECONDS)

    @app.get('/api/references')
    def references():
        # Read-only: bundles are registered by the local operator, never uploaded.
        listed = catalogue(reference_root)
        listed['references'] = [r for r in listed['references'] if r['context']['exercise'] in EXERCISES]
        return listed

    @app.post('/api/reviews', status_code=202)
    async def upload(request: Request):
        rotation = request.query_params.get('rotation', 'auto')
        if rotation not in ('auto', '0', '90', '180', '270'):
            raise HTTPException(422, 'Invalid rotation')
        exercise = request.query_params.get('exercise', 'pullup')
        if exercise not in EXERCISES:
            raise HTTPException(422, 'This prototype currently supports pull-ups and push-ups only.')
        selection = None
        reference = request.query_params.get('reference')
        if reference:
            # The athlete DECLARES their camera view; it must equal the reference's.
            declared = dict(exercise=exercise, **{key: request.query_params.get(key, '')
                                                  for key in ('variant', 'view', 'side', 'facing')})
            try:
                selection = await asyncio.to_thread(select_reference, reference, declared, reference_root)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                raise HTTPException(422, 'That reference is unavailable or does not match the declared camera view.')
        name = unquote(request.headers.get('x-filename', 'video.mp4'))
        name = name.replace('\\', '/').split('/')[-1][:160]
        if Path(name).suffix.lower() not in ('.mp4', '.mov'):
            raise HTTPException(415, 'Choose an MP4 or MOV video.')
        length = request.headers.get('content-length')
        try:
            if length is not None and (int(length) <= 0 or int(length) > MAX_BYTES):
                raise HTTPException(413, 'Video must be between 1 byte and 128 MB.')
        except ValueError:
            raise HTTPException(400, 'Invalid upload size')
        async with lock:
            if reserved:
                raise HTTPException(409, 'Another review is processing. Please wait for it to finish.')
            used = sum(p.stat().st_size for p in storage.rglob('*') if p.is_file())
            if used > MAX_STORAGE or shutil.disk_usage(storage).free < 1024**3:
                raise HTTPException(507, 'Local review storage is full. Delete an older review first.')
            identifier = uuid.uuid4().hex
            reserved.add(identifier)
            folder = job_path(storage, identifier)
            folder.mkdir()
        try:
            size = 0
            with (folder/'source.mp4').open('xb') as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, 'Video exceeds 128 MB.')
                    stream.write(chunk)
            with (folder/'source.mp4').open('rb') as stream:
                header = stream.read(64)
            if size < 16 or b'ftyp' not in header:
                raise HTTPException(415, 'The file is not a supported MP4/MOV container.')
            write_status(folder, id=identifier, filename=name, exercise=exercise, rotation=rotation,
                         reference_selection=selection,
                         status='queued', stage='queued', progress=0, error=None)
            tasks[identifier] = asyncio.create_task(supervise(identifier))
            return dict(id=identifier)
        except BaseException:
            reserved.discard(identifier)
            # This newly allocated UUID directory is verified by job_path above.
            shutil.rmtree(folder)
            raise

    @app.get('/api/reviews/{identifier}')
    def status(identifier: str):
        folder = existing(identifier)
        data = read_status(folder)
        if data['status'] == 'completed':
            data['report'] = add_repetition_assessments(
                json.loads((folder/'report.json').read_text(encoding='utf-8')), folder)
        return data

    @app.get('/api/reviews/{identifier}/files/{kind}')
    def artifact(identifier: str, kind: str):
        folder = existing(identifier)
        names = {'video': ('review.mp4', 'video/mp4'), 'poster': ('poster.jpg', 'image/jpeg'),
                 'report': ('report.json', 'application/json'), 'audio': ('coach.wav', 'audio/wav')}
        if kind not in names or read_status(folder)['status'] != 'completed':
            raise HTTPException(404, 'Artifact not available')
        name, media = names[kind]
        path = folder/name
        if not path.is_file():
            raise HTTPException(404, 'Artifact not available')
        if kind == 'report':
            return JSONResponse(add_repetition_assessments(
                json.loads(path.read_text(encoding='utf-8')), folder))
        return FileResponse(path, media_type=media)

    @app.delete('/api/reviews/{identifier}')
    async def delete(identifier: str):
        folder = existing(identifier)
        if identifier in reserved:
            raise HTTPException(409, 'Wait until processing finishes before deleting this review.')
        # existing() verifies the resolved directory is a direct child of storage.
        await asyncio.to_thread(shutil.rmtree, folder)
        return {'deleted': True}

    app.mount('/static', StaticFiles(directory=ROOT/'server/web'), name='static')
    return app


app = create_app()
