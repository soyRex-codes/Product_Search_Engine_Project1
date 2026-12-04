# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""test_integration.py checks the data and HTTP boundaries around BM25.

It creates tiny Parquet fixtures and starts a loopback server to exercise the
data adapter and demo without downloading the ESCI samples.
"""

from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen
import unittest

import duckdb

from product_search.bm25 import BM25Index, Product
from product_search.demo import make_handler, render_page
from product_search.esci import QueryPool, build_benchmark_index, load_query_pools


class PreparedDataTests(unittest.TestCase):
    def test_rejects_conflicting_query_text_for_one_id(self):
        with TemporaryDirectory() as directory, duckdb.connect() as connection:
            sample = Path(directory) / "ambiguous.parquet"
            connection.execute("""
                COPY (
                    SELECT * FROM (VALUES (1, 'charger', 'a', 'us'), (1, 'toner', 'b', 'us'))
                    AS rows(query_id, query, product_id, product_locale)
                ) TO ? (FORMAT PARQUET)
            """, [str(sample)])
            with self.assertRaisesRegex(ValueError, "Conflicting query text for query ID 1"):
                load_query_pools(sample)

    def test_builds_combined_catalog_and_reads_only_scoring_inputs(self):
        with TemporaryDirectory() as directory, duckdb.connect() as connection:
            data_dir = Path(directory)
            connection.execute("""
                CREATE TABLE sample (
                    query_id BIGINT, query VARCHAR, product_id VARCHAR, product_locale VARCHAR,
                    product_title VARCHAR, product_text VARCHAR
                )
            """)
            connection.execute("""
                INSERT INTO sample VALUES
                (1, 'hp67', 'a', 'us', 'HP67 cartridge', 'HP67 cartridge'),
                (1, 'hp67', 'b', 'us', 'HP65 cartridge', 'HP65 cartridge')
            """)
            development = data_dir / "development.parquet"
            connection.execute("COPY sample TO ? (FORMAT PARQUET)", [str(development)])
            connection.execute("DELETE FROM sample")
            connection.execute("""
                INSERT INTO sample VALUES
                (2, 'toner', 'a', 'us', 'HP67 cartridge', 'HP67 cartridge'),
                (2, 'toner', 'c', 'us', 'Toner', 'Toner')
            """)
            evaluation = data_dir / "evaluation.parquet"
            connection.execute("COPY sample TO ? (FORMAT PARQUET)", [str(evaluation)])

            self.assertEqual(load_query_pools(development), [QueryPool(1, "hp67", ("a", "b"))])
            shared_index = build_benchmark_index(data_dir)
            self.assertEqual(len(shared_index), 3)
            self.assertEqual(shared_index.search("toner")[0].product_id, "c")

            connection.execute("UPDATE sample SET product_text = 'Different' WHERE product_id = 'a'")
            connection.execute("COPY sample TO ? (FORMAT PARQUET)", [str(evaluation)])
            with self.assertRaisesRegex(ValueError, "duplicate product"):
                build_benchmark_index(data_dir)


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        products = [
            Product("a", "HP67 cartridge <black>", "HP67 cartridge <black> Works with selected HP printers."),
            Product("b", "HP65 cartridge", "HP65 cartridge"),
        ]
        cls.index = BM25Index(products)
        cls.rankers = {"bm25": cls.index.search}
        for mode in ("dense", "hybrid", "bm25_reranked", "hybrid_reranked"):
            cls.rankers[mode] = lambda query: cls.index.search("HP65")
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(cls.index, rankers=cls.rankers)
        )
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def get(self, path):
        with urlopen(self.base_url + path, timeout=5) as response:
            return response.headers.get_content_type(), response.read().decode("utf-8")

    def test_homepage_and_stylesheet(self):
        content_type, page = self.get("/")
        self.assertEqual(content_type, "text/html")
        self.assertIn("2 products", page)
        self.assertNotIn('id="results-heading"', page)
        self.assertEqual(self.get("/search.css")[0], "text/css")

    def test_selects_each_mode_and_keeps_it_in_example_links(self):
        for mode in self.rankers:
            with self.subTest(mode=mode):
                _, page = self.get("/?" + urlencode({"q": "HP67", "mode": mode}))
                self.assertIn(f'<option value="{mode}" selected>', page)
                self.assertIn(f"&amp;mode={mode}", page)
                self.assertIn('value="HP67"', page)
                self.assertIn("ranking time", page)
                self.assertEqual("HP65 cartridge" in page, mode != "bm25")
                self.assertEqual('class="score"' in page, not mode.endswith("reranked"))

    def test_bm25_only_homepage_hides_selector(self):
        page = render_page(self.index, "HP67")
        self.assertNotIn('<select id="mode"', page)
        self.assertIn("HP67 cartridge &lt;black&gt;", page)

    def test_ranks_and_displays_results_with_latency(self):
        _, page = self.get("/?" + urlencode({"q": "HP67 <script>"}))
        self.assertIn("HP67 cartridge &lt;black&gt;", page)
        self.assertIn("Works with selected HP printers.", page)
        self.assertNotIn("HP65 cartridge", page)
        self.assertIn("HP67 &lt;script&gt;", page)
        self.assertNotIn("<script>", page)
        self.assertRegex(page, r"\d+\.\d{3} ms ranking time")

    def test_handles_no_results_and_bad_requests(self):
        self.assertIn("No matching products", self.get("/?q=unknown")[1])
        for path, status in [
            ("/missing", 404),
            ("/?q=charger&mode=unknown", 400),
            ("/?q=" + "a" * 201, 400),
            ("/?" + "&".join(f"param{i}=value" for i in range(9)), 400),
        ]:
            with self.subTest(status=status):
                with self.assertRaises(HTTPError) as error:
                    self.get(path)
                with error.exception:
                    self.assertEqual(error.exception.code, status)
