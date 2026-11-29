"""Protect the entire single-workspace app without embedding secrets in the UI."""
import base64
import binascii
import hmac
from urllib.parse import urlsplit
from starlette.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders


class SecurityMiddleware:
    def __init__(self,app,settings):
        self.app,self.settings=app,settings

    async def __call__(self,scope,receive,send):
        if scope['type']!='http': return await self.app(scope,receive,send)
        s=self.settings; headers=Headers(scope=scope)
        async def secure_send(message):
            if message['type']=='http.response.start':
                h=MutableHeaders(scope=message)
                h['X-Content-Type-Options']='nosniff'
                h['X-Frame-Options']='DENY'
                h['Referrer-Policy']='same-origin'
                h['Permissions-Policy']='camera=(), microphone=(), geolocation=()'
                h['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
                if scope['path'].startswith('/api/') or scope['path']=='/': h['Cache-Control']='no-store'
                if s.production: h['Strict-Transport-Security']='max-age=31536000'
            await send(message)
        async def reject(status,message,extra=None):
            return await JSONResponse({'detail':message},status_code=status,headers=extra)(scope,receive,secure_send)
        # Parse exactly one Host header; don't trust forwarded host values.
        host_values=headers.getlist('host')
        if len(host_values)!=1: return await reject(400,'Invalid host')
        try:
            parsed_host=urlsplit('//'+host_values[0])
            host=parsed_host.hostname
            port=parsed_host.port
            valid_host=bool(host in tuple(x.strip('[]') for x in s.hosts) and not
                            (parsed_host.username or parsed_host.path or parsed_host.query or parsed_host.fragment or any(c.isspace() for c in host_values[0])))
        except ValueError: valid_host=False
        if not valid_host: return await reject(400,'Invalid host')
        if scope['path']=='/livez' and scope['method']=='GET':
            return await JSONResponse({'status':'ok'})(scope,receive,secure_send)
        if s.password:
            user=password=''
            try:
                scheme,value=headers.get('authorization','').split(' ',1)
                if scheme.lower()=='basic' and len(headers.getlist('authorization'))==1: user,password=base64.b64decode(value,validate=True).decode('utf-8').split(':',1)
            except (ValueError,UnicodeError,binascii.Error): pass
            valid_user=hmac.compare_digest(user.encode(),s.username.encode())
            valid_password=hmac.compare_digest(password.encode(),s.password.encode())
            if not (valid_user and valid_password):
                return await reject(401,'Authentication required',{'WWW-Authenticate':'Basic realm="VeriTrace", charset="UTF-8"'})
        if scope['method'] not in ('GET','HEAD','OPTIONS'):
            origin=headers.get('origin')
            if origin:
                try:
                    parsed=urlsplit(origin)
                    allowed=origin==s.origin if s.production else parsed.scheme=='http' and parsed.hostname in ('localhost','127.0.0.1','::1') and not (parsed.username or parsed.path or parsed.query or parsed.fragment)
                except ValueError: allowed=False
                allowed=allowed and len(headers.getlist('origin'))==1
                if not allowed: return await reject(403,'Cross-origin request rejected')
            if headers.get('sec-fetch-site')=='cross-site': return await reject(403,'Cross-site request rejected')
        await self.app(scope,receive,secure_send)
