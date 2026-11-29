"""Transactional local history; original uploads are never stored here."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

PRIVATE = {'preview', 'frame_images', 'evidence_images', 'created_monotonic'}


def public_job(job):
    return {k:v for k,v in job.items() if k not in PRIVATE}


class History:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute('PRAGMA foreign_keys=ON')
        connection.execute('PRAGMA secure_delete=ON')
        connection.executescript('''
            CREATE TABLE IF NOT EXISTS analyses (
              id TEXT PRIMARY KEY, created_at TEXT NOT NULL, filename TEXT NOT NULL,
              media_type TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS assets (
              analysis_id TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
              name TEXT NOT NULL, content BLOB NOT NULL, PRIMARY KEY(analysis_id,name));
        ''')
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self, job):
        payload = public_job(job)
        payload['saved'] = True
        payload.pop('history_error', None)
        assets = {}
        if job.get('preview'): assets['preview'] = job['preview']
        for index, content in job.get('frame_images', {}).items():
            assets[f'frame/{index}'] = content
        for index, views in job.get('evidence_images', {}).items():
            for view, content in views.items(): assets[f'evidence/{index}/{view}'] = content
        serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            count=db.execute('SELECT COUNT(*) FROM analyses WHERE id != ?', (job['id'],)).fetchone()[0]
            if count >= 1000:
                raise ValueError('History record limit reached (1000). Delete saved analyses to free space.')
            used = db.execute('SELECT COALESCE(SUM(length(content)),0) FROM assets WHERE analysis_id != ?', (job['id'],)).fetchone()[0]
            if used + sum(len(b) for b in assets.values()) > 250*1024*1024:
                raise ValueError('History evidence limit reached (250 MB). Delete saved analyses to free space.')
            db.execute('INSERT OR REPLACE INTO analyses VALUES (?,?,?,?,?,?)',
                       (job['id'], job.get('created_at',''), job.get('filename','Untitled'),
                        job.get('result',{}).get('media_type',job.get('media_type','image')), job['status'], serialized))
            db.executemany('INSERT INTO assets VALUES (?,?,?)', [(job['id'],name,blob) for name,blob in assets.items()])

    def recover_interrupted(self):
        """Mark previously accepted work failed after a single-process restart."""
        with self.connect() as db:
            for job_id,payload in db.execute("SELECT id,payload FROM analyses WHERE status IN ('queued','processing')").fetchall():
                job=json.loads(payload)
                job.update(status='failed',stage='Service restarted',error='The service restarted before this analysis completed. Please upload the media again.')
                db.execute('UPDATE analyses SET status=?,payload=? WHERE id=?',('failed',json.dumps(job,ensure_ascii=False,allow_nan=False),job_id))

    def load(self, job_id, include_assets=True):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM analyses WHERE id=?',(job_id,)).fetchone()
            if row is None: return None
            job = json.loads(row[0])
            if not include_assets: return job
            for name, content in db.execute('SELECT name,content FROM assets WHERE analysis_id=?',(job_id,)):
                parts = name.split('/')
                if name == 'preview': job['preview'] = content
                elif parts[0] == 'frame': job.setdefault('frame_images',{})[int(parts[1])] = content
                elif parts[0] == 'evidence': job.setdefault('evidence_images',{}).setdefault(int(parts[1]),{})[parts[2]] = content
            return job

    def list(self, limit=10, offset=0):
        with self.connect() as db:
            count = db.execute('SELECT COUNT(*) FROM analyses').fetchone()[0]
            rows = db.execute('SELECT payload FROM analyses ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?', (limit,offset)).fetchall()
        items = []
        for (payload,) in rows:
            job = json.loads(payload)
            result = job.get('result',{})
            items.append({k:job.get(k) for k in ('id','filename','created_at','status')} |
                         {'media_type':result.get('media_type',job.get('media_type','image')),
                          'score':result.get('score'), 'verdict':result.get('verdict'),
                         'analysis_mode': result.get('analysis_mode', 'facial'),
                         'confidence': result.get('confidence'), 'media_assessment': result.get('media_assessment'),
                          'stability_checked':bool(result.get('stability'))})
        return {'items':items, 'total':count, 'limit':limit, 'offset':offset}

    def asset(self, job_id, name):
        with self.connect() as db:
            row=db.execute('SELECT content FROM assets WHERE analysis_id=? AND name=?',(job_id,name)).fetchone()
            return row[0] if row else None

    def delete(self, job_id):
        with self.connect() as db:
            deleted = db.execute('DELETE FROM analyses WHERE id=?',(job_id,)).rowcount
        return bool(deleted)
