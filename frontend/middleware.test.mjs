import test from 'node:test';
import assert from 'node:assert/strict';
import middleware from './middleware.js';

test('proxy fails closed and never forwards browser cookies or authorization', () => {
  const saved={...process.env};
  try {
    delete process.env.LOCAL_BACKEND_URL;
    assert.equal(middleware(new Request('https://app.test/api/health')).status,503);
    process.env.LOCAL_BACKEND_URL='https://sample.trycloudflare.com';
    process.env.LOCAL_BACKEND_AUTH='Basic test-server-credential';
    process.env.LOCAL_BACKEND_ORIGIN='https://app.test';
    assert.equal(middleware(new Request('https://app.test/api/analyses',{headers:{origin:'https://attacker.test'}})).status,403);
    const response=middleware(new Request('https://app.test/api/health',{headers:{cookie:'private-session=x',authorization:'Bearer browser-secret'}}));
    assert.equal(response.headers.get('x-middleware-rewrite'),'https://sample.trycloudflare.com/api/health');
    assert.equal(response.headers.get('x-middleware-request-authorization'),'Basic test-server-credential');
    assert.equal(response.headers.get('x-middleware-request-cookie'),null);
    process.env.LOCAL_BACKEND_URL='https://attacker.test';
    assert.equal(middleware(new Request('https://app.test/api/health')).status,503);
    process.env.LOCAL_BACKEND_URL='not-a-url';
    assert.equal(middleware(new Request('https://app.test/api/health')).status,503);
  } finally {process.env=saved;}
});
