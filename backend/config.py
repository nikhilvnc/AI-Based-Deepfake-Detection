"""Explicit local and protected single-workspace deployment settings."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    production: bool
    data_dir: Path
    username: str
    password: str = field(repr=False)
    origin: str
    hosts: tuple[str, ...]

    @classmethod
    def from_env(cls):
        mode=os.getenv('VERITRACE_ENV','local')
        if mode not in ('local','production'): raise ValueError('VERITRACE_ENV must be local or production')
        production=mode=='production'
        username=os.getenv('VERITRACE_USERNAME','')
        password=os.getenv('VERITRACE_PASSWORD','')
        origin=os.getenv('VERITRACE_PUBLIC_ORIGIN','').rstrip('/')
        parsed=urlsplit(origin)
        if origin: _=parsed.port
        if production:
            if not username or ':' in username or len(password)<24:
                raise ValueError('Production requires a username and a random password of at least 24 characters')
            if parsed.scheme!='https' or not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.username:
                raise ValueError('VERITRACE_PUBLIC_ORIGIN must be an HTTPS origin without path or credentials')
        elif bool(username)!=bool(password):
            raise ValueError('Set both VERITRACE_USERNAME and VERITRACE_PASSWORD, or neither')
        hosts=(parsed.hostname,) if production else ('127.0.0.1','localhost','[::1]','testserver')
        return cls(production,Path(os.getenv('VERITRACE_DATA_DIR',str(ROOT/'data'))).resolve(),username,password,origin,hosts)


settings=Settings.from_env()
