# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""demo.py serves the five-mode catalog search page.

It receives the catalog and ranking functions from __main__.py, validates
incoming searches, and renders the selected ranking with server-side timing.
The page and styles live in static/search.html and static/search.css.
"""

from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from textwrap import shorten
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

from .bm25 import BM25Index


_STATIC = Path(__file__).with_name("static")
_PAGE = Template((_STATIC / "search.html").read_text(encoding="utf-8"))
_STYLES = (_STATIC / "search.css").read_bytes()
_MAX_QUERY_LENGTH = 200
_MODE_LABELS = {
    "bm25": "BM25",
    "dense": "Dense cosine",
    "hybrid": "Hybrid (RRF)",
    "bm25_reranked": "BM25 + cross-encoder",
    "hybrid_reranked": "Hybrid + cross-encoder",
}
_SCORE_LABELS = {"bm25": "BM25", "dense": "Cosine", "hybrid": "RRF"}


def render_page(index: BM25Index, query: str = "", *, mode: str = "bm25", rankers=None) -> str:
    """Render the form and, when a query is present, its ranked product list."""
    if rankers is None:
        rankers = {"bm25": index.search}
    options = "".join(
        f'<option value="{key}"{" selected" if key == mode else ""}>{label}</option>'
        for key, label in _MODE_LABELS.items() if key in rankers
    )
    mode_control = (
        '<div class="mode-control"><label for="mode">Ranking method</label>'
        f'<select id="mode" name="mode">{options}</select></div>'
        if len(rankers) > 1 else ""
    )

    results_html = ""
    if query:
        # Measure ranking separately from HTML rendering and network transfer.
        started = perf_counter()
        ranked = rankers[mode](query)
        elapsed_ms = (perf_counter() - started) * 1_000
        # Reranked lists can contain scores on different scales. Show their rank instead.
        score_label = _SCORE_LABELS.get(mode)
        cards = []
        for result in ranked:
            product = index.product(result.product_id)
            bullets = product.text.removeprefix(product.title)
            summary = shorten(bullets, width=240, placeholder="…")
            summary_html = f'<p class="snippet">{escape(summary)}</p>' if summary else ""
            score = (f'<p class="score"><span>{score_label}</span> {result.score:.3f}</p>'
                     if score_label else "")
            cards.append(
                f'<li class="product{" with-score" if score_label else ""}"><div class="product-content">'
                f'<h3>{escape(product.title)}</h3>{summary_html}'
                f'<p class="product-id">Product ID <span>{escape(product.product_id)}</span></p>'
                f'</div>{score}</li>'
            )

        count = len(ranked)
        content = (
            f'<ol class="products">{"".join(cards)}</ol>'
            if cards else '<p class="empty">No matching products. Try a product name or model number.</p>'
        )
        results_html = (
            '<section class="results" aria-labelledby="results-heading">'
            '<div class="results-heading">'
            f'<h2 id="results-heading">Search results <span class="method">{_MODE_LABELS[mode]}</span></h2>'
            f'<p>{count} {"product" if count == 1 else "products"} shown'
            f' <span class="metric"> · {elapsed_ms:.3f} ms ranking time</span></p></div>'
            f'{content}</section>'
        )

    return _PAGE.substitute(
        catalog_size=f"{len(index):,}", query=escape(query), mode=mode,
        mode_control=mode_control, results=results_html,
    )


def make_handler(index: BM25Index, *, rankers=None) -> type[BaseHTTPRequestHandler]:
    """Share the catalog and pretrained models across HTTP requests."""
    if rankers is None:
        rankers = {"bm25": index.search}
    # Run one search at a time so concurrent requests do not compete for the same models.
    search_lock = Lock()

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
                params = parse_qs(
                    target.query, max_num_fields=8, errors="strict", keep_blank_values=True
                )
                query = params.get("q", [""])[0].strip()
                mode = params.get("mode", ["bm25"])[0]
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid search request")
                return

            if len(query) > _MAX_QUERY_LENGTH:
                self.send_error(HTTPStatus.BAD_REQUEST, "Search query is too long")
                return
            if mode not in rankers:
                self.send_error(HTTPStatus.BAD_REQUEST, "Unknown ranking method")
                return
            with search_lock:
                page = render_page(index, query, mode=mode, rankers=rankers)
            self._send_content(page.encode("utf-8"), "text/html")

    return SearchHandler


def serve(index: BM25Index, port: int, *, rankers=None) -> None:
    """Start a local-only demo server and close it on interruption."""
    with ThreadingHTTPServer(("127.0.0.1", port), make_handler(index, rankers=rankers)) as server:
        print(f"Searching {len(index):,} products at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
