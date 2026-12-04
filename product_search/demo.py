# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""demo.py serves the local BM25 search page.

It receives the development index from __main__.py, validates incoming
queries, and renders ranked results with server-side timing. The page and
styles live in static/search.html and static/search.css.
"""

from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from textwrap import shorten
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

from .bm25 import BM25Index


_STATIC = Path(__file__).with_name("static")
_PAGE = Template((_STATIC / "search.html").read_text(encoding="utf-8"))
_STYLES = (_STATIC / "search.css").read_bytes()
_MAX_QUERY_LENGTH = 200


def render_page(index: BM25Index, query: str = "") -> str:
    """Render the form and, when a query is present, its ranked product list."""
    results_html = ""
    if query:
        # Measure ranking separately from HTML rendering and network transfer.
        started = perf_counter()
        ranked = index.search(query)
        elapsed_ms = (perf_counter() - started) * 1_000
        cards = []
        for result in ranked:
            product = index.product(result.product_id)
            bullets = product.text.removeprefix(product.title)
            summary = shorten(bullets, width=240, placeholder="…")
            summary_html = f'<p class="snippet">{escape(summary)}</p>' if summary else ""
            cards.append(
                '<li class="product"><div class="product-content">'
                f'<h3>{escape(product.title)}</h3>{summary_html}'
                f'<p class="product-id">Product ID <span>{escape(product.product_id)}</span></p>'
                f'</div><p class="score"><span>BM25</span> {result.score:.3f}</p></li>'
            )

        count = len(ranked)
        content = (
            f'<ol class="products">{"".join(cards)}</ol>'
            if cards else '<p class="empty">No matching products. Try a product name or model number.</p>'
        )
        results_html = (
            '<section class="results" aria-labelledby="results-heading">'
            '<div class="results-heading"><h2 id="results-heading">Search results</h2>'
            f'<p>{count} {"product" if count == 1 else "products"} shown'
            f' <span class="metric"> · {elapsed_ms:.3f} ms ranking time</span></p></div>'
            f'{content}</section>'
        )

    return _PAGE.substitute(catalog_size=f"{len(index):,}", query=escape(query), results=results_html)


def make_handler(index: BM25Index) -> type[BaseHTTPRequestHandler]:
    """Share one prebuilt, read-only search index across HTTP requests."""
    class SearchHandler(BaseHTTPRequestHandler):
        def _send_content(self, payload: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            try:
                target = urlsplit(self.path)
                if target.path == "/search.css":
                    self._send_content(_STYLES, "text/css")
                    return
                if target.path != "/":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                params = parse_qs(target.query, max_num_fields=8, errors="strict")
                query = params.get("q", [""])[0].strip()
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid search request")
                return

            if len(query) > _MAX_QUERY_LENGTH:
                self.send_error(HTTPStatus.BAD_REQUEST, "Search query is too long")
                return
            self._send_content(render_page(index, query).encode("utf-8"), "text/html")

    return SearchHandler


def serve(index: BM25Index, port: int) -> None:
    """Start a local-only demo server and close it on interruption."""
    with ThreadingHTTPServer(("127.0.0.1", port), make_handler(index)) as server:
        print(f"Searching {len(index):,} products at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
