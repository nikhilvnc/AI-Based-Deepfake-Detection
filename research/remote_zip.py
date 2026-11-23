"""Read selected members of a public ZIP using exact HTTP byte ranges.

Central-directory CRC32 is checked per member. This does not claim to verify
the full archive MD5 without downloading the full archive.
"""
import hashlib
import io
import json
import struct
import time
import threading
import zipfile
import zlib
from pathlib import Path

import requests

_request_lock=threading.Lock()
_next_request=0.


def throttle(delay=.7):
    global _next_request
    while True:
        with _request_lock:
            now=time.monotonic()
            pause=max(0,_next_request-now)
            if not pause:
                _next_request=now+delay
                return
        # Recheck a shared retry deadline rather than reserving slots in advance.
        time.sleep(min(pause,30))


def fetch_range(url,start,end,size):
    global _next_request
    for attempt in range(10):
        try:
            throttle()
            with requests.get(url+f'?range_start={start}&range_end={end}',
                              headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(30,60)) as response:
                if response.status_code==429:
                    try:delay=max(60,float(response.headers.get('Retry-After',60)))
                    except ValueError:delay=120
                    with _request_lock:_next_request=max(_next_request,time.monotonic()+delay)
                    print(f'Zenodo rate limit: waiting at least {delay:.0f}s before retry',flush=True)
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                    raise ValueError('HTTP server returned an unexpected byte range')
                result=bytearray()
                for block in response.iter_content(1024*1024):
                    result.extend(block)
                    if len(result)>end-start+1:
                        raise ValueError('Range response exceeds requested size')
                if len(result)!=end-start+1:
                    raise requests.ConnectionError('Incomplete byte range')
                return bytes(result)
        except requests.RequestException:
            if attempt==9: raise
            time.sleep(min(2**attempt,20))


class RangeFile(io.RawIOBase):
    def __init__(self,url,size):
        self.url,self.size,self.position=url,size,0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.position
    def seek(self,offset,whence=0):
        self.position = offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        return self.position
    def read(self,count=-1):
        count=min(count if count>=0 else self.size,self.size-self.position)
        if count<=0:return b''
        if count>16*1024*1024:raise ValueError('Unexpectedly large ZIP central directory read')
        data=fetch_range(self.url,self.position,self.position+count-1,self.size)
        self.position+=len(data)
        return data


class RemoteZip:
    def __init__(self,url,size,cache):
        self.url,self.size,self.cache=url,size,Path(cache)
        self.cache.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(RangeFile(url,size)) as directory:
            self.entries=directory.infolist()
        (self.cache/'archive-index.json').write_text(json.dumps({'url':url,'archive_bytes':size,
            'verification':'Per-member ZIP CRC32; complete archive MD5 not checked',
            'members':[{'name':e.filename,'crc32':e.CRC,'size':e.file_size,'compressed_size':e.compress_size,
                        'offset':e.header_offset} for e in self.entries]},indent=2),encoding='utf-8')
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def infolist(self):return self.entries
    def read(self,entry):
        if entry.file_size>30_000_000 or entry.compress_size>30_000_000 or entry.flag_bits & 1:
            raise ValueError('Oversized or encrypted ZIP member')
        path=self.cache/(hashlib.sha256(entry.filename.encode()).hexdigest()+'.bin')
        if path.exists():
            raw=path.read_bytes()
            if len(raw)==entry.file_size and zlib.crc32(raw)==entry.CRC:return raw
            raise ValueError('Cached member failed CRC32')
        # One request for header and compressed bytes; permit local-header extras.
        end=min(self.size-1,entry.header_offset+entry.compress_size+4095)
        packed=fetch_range(self.url,entry.header_offset,end,self.size)
        header=packed[:30]
        fields=struct.unpack('<4s5H3I2H',header)
        if fields[0]!=b'PK\x03\x04':raise ValueError('Invalid local ZIP header')
        local_start=30+fields[-2]+fields[-1]
        if local_start+entry.compress_size>len(packed):
            start=entry.header_offset+local_start
            compressed=fetch_range(self.url,start,start+entry.compress_size-1,self.size)
        else:compressed=packed[local_start:local_start+entry.compress_size]
        if entry.compress_type==zipfile.ZIP_STORED:raw=compressed
        elif entry.compress_type==zipfile.ZIP_DEFLATED:
            decompressor=zlib.decompressobj(-15)
            raw=decompressor.decompress(compressed,entry.file_size+1)
            if not decompressor.eof:raise ValueError('Invalid or oversized compressed member')
        else:raise ValueError('Unsupported ZIP compression')
        if len(raw)!=entry.file_size or zlib.crc32(raw)!=entry.CRC:
            raise ValueError('Member CRC32 or size mismatch')
        temporary=path.with_suffix('.part')
        temporary.write_bytes(raw);temporary.replace(path)
        return raw
