/*
 * Minimal static server for an Edge Impulse Studio extension.
 *
 * The only thing a plain static file server can't do is set the
 * Content-Security-Policy response header that limits who may frame your app
 * to Studio. That is the whole reason this file exists.
 *
 * Serves everything next to it, so the layout is:
 *
 *   index.html
 *   public/assets/…   Argon, Font Awesome, ei-tokens.css, the API bindings
 *   public/fonts/…    Open Sans — mobileclient.css asks for /public/fonts
 *                     absolutely
 *   public/assets/ort, public/assets/js-yaml   onnxruntime-web and js-yaml
 *
 *   node server.js            # http://localhost:8080
 *
 * Two ways to try it:
 *   - standalone: open http://localhost:8080/ and paste a key from
 *     Dashboard → Keys into the configure screen;
 *   - embedded: register a project-visibility extension whose URL is
 *     http://localhost:8080/ — Studio accepts http:// for localhost, and Chrome
 *     and Firefox let an HTTPS page frame it. If your browser blocks it, put an
 *     HTTPS tunnel (ngrok / cloudflared) in front and register that URL.
 *
 * Testing against another Studio (staging, self-hosted)? Set STUDIO_ORIGIN to
 * it so that Studio is allowed to frame you.
 */

const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = process.env.PORT || 8080;
const ROOT = __dirname;

// Name the specific origin. Not a wildcard, and never X-Frame-Options: DENY.
const STUDIO_ORIGIN = process.env.STUDIO_ORIGIN || 'https://studio.edgeimpulse.com';
const CSP = `frame-ancestors 'self' ${STUDIO_ORIGIN};`;

const TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.wasm': 'application/wasm',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
    '.ttf': 'font/ttf',
    '.eot': 'application/vnd.ms-fontobject',
};

http.createServer((req, res) => {
    // Parse against a fixed base (the Host header is client-controlled) and
    // reject anything malformed instead of letting it throw.
    let rel;
    try {
        rel = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
    } catch (err) {
        res.writeHead(400).end('Bad request');
        return;
    }
    if (rel.includes('\0')) {
        res.writeHead(400).end('Bad request');
        return;
    }
    if (rel === '/') rel = '/index.html';

    // Contain path traversal. Compare against ROOT plus a separator, or a
    // sibling directory such as `${ROOT}-secrets` would pass the check.
    const file = path.resolve(ROOT, '.' + rel);
    if (!file.startsWith(ROOT + path.sep)) {
        res.writeHead(403).end('Forbidden');
        return;
    }

    fs.readFile(file, (err, body) => {
        if (err) {
            res.writeHead(404, { 'Content-Security-Policy': CSP }).end('Not found');
            return;
        }
        res.writeHead(200, {
            'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream',
            // Required: Studio embeds you cross-site.
            'Content-Security-Policy': CSP,
            'Referrer-Policy': 'no-referrer',
            'X-Content-Type-Options': 'nosniff',
        }).end(body);
    });
}).listen(PORT, () => {
    console.log(`Extension on http://localhost:${PORT}`);
    console.log(`  frame-ancestors 'self' ${STUDIO_ORIGIN}`);
    console.log(`  standalone: http://localhost:${PORT}/ (paste a key into the configure screen)`);
    console.log(`  embedded:   register http://localhost:${PORT}/ as an extension URL`);
});
