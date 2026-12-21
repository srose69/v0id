"""A static file server that sends the headers a page needs to share memory between threads (cross-origin isolation):

    python serve.py [port]        then open http://localhost:8000/

Any real web server works the same way when it sends
    Cross-Origin-Opener-Policy: same-origin
    Cross-Origin-Embedder-Policy: require-corp
(or `credentialless`). Without them the model still runs, on one thread.
"""
import http.server
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.wasm': 'application/wasm', '.js': 'text/javascript', '.mjs': 'text/javascript'}

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f'http://localhost:{port}/  (cross-origin isolated)')
    http.server.ThreadingHTTPServer(('', port), Handler).serve_forever()
