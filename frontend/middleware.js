import { rewrite } from '@vercel/functions';

// This gateway requires Vercel Deployment Protection on every deployed domain.
// Keep these credentials server-only; never use a VITE_ prefix.
export default function middleware(request) {
  const incoming = new URL(request.url);
  const origin = request.headers.get('origin');
  if ((origin && origin !== incoming.origin) || request.headers.get('sec-fetch-site') === 'cross-site') {
    return Response.json({detail:'Cross-site request rejected'}, {status:403});
  }
  const { LOCAL_BACKEND_URL, LOCAL_BACKEND_AUTH, LOCAL_BACKEND_ORIGIN } = process.env;
  if (!LOCAL_BACKEND_URL || !LOCAL_BACKEND_AUTH || !LOCAL_BACKEND_ORIGIN) {
    return Response.json({detail:'The local prototype backend is not connected.'}, {status:503});
  }
  let backend;
  try { backend = new URL(LOCAL_BACKEND_URL); }
  catch { return Response.json({detail:'Invalid backend configuration.'}, {status:503}); }
  if (backend.protocol !== 'https:' || !backend.hostname.endsWith('.trycloudflare.com') || backend.username || backend.password || backend.pathname !== '/' || backend.search || backend.hash) {
    return Response.json({detail:'Invalid backend configuration.'}, {status:503});
  }
  const target = new URL(incoming.pathname + incoming.search, backend.origin);
  const headers = new Headers();
  for (const name of ['accept','content-type','content-length','range']) {
    if (request.headers.has(name)) headers.set(name, request.headers.get(name));
  }
  headers.set('authorization', LOCAL_BACKEND_AUTH);
  headers.set('origin', LOCAL_BACKEND_ORIGIN);
  headers.set('sec-fetch-site', 'same-origin');
  return rewrite(target, {request:{headers}, headers:{'Cache-Control':'private, no-store'}});
}

export const config = {matcher:['/api/:path*'], runtime:'nodejs'};
