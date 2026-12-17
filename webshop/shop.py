"""The WebShop environment (https://github.com/princeton-nlp/WebShop) with the 1,000-product set, in text mode.

WebShop searches with Lucene, which needs Java.  As in the paper's runs, a BM25 index over the same documents takes its place."""
import json
import os
import random
import re
import sys
import threading
import types

PRODUCTS, ENV_SEED = 1000, 0
_LOCK = threading.Lock()


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Searcher:
    """The two calls WebShop makes on its Lucene index."""

    def __init__(self, index_dir):
        from rank_bm25 import BM25Okapi
        with open(os.path.join(index_dir, "documents.jsonl"), encoding="utf-8") as f:
            self.lines = {json.loads(line)["id"]: line for line in f if line.strip()}
        self.ids = list(self.lines)
        self.bm25 = BM25Okapi([_words(json.loads(self.lines[i])["contents"]) for i in self.ids])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(_words(str(query)))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        hits = [i for i in order if scores[i] > 0] or order
        return [types.SimpleNamespace(docid=self.ids[i], score=float(scores[i])) for i in hits]

    def doc(self, docid):
        return types.SimpleNamespace(raw=lambda: self.lines[docid])


def _install():
    root = os.environ.get("WEBSHOP_DIR")
    if not root:
        raise SystemExit("set WEBSHOP_DIR to a checkout of princeton-nlp/WebShop with the small data set")
    if root not in sys.path:
        sys.path.insert(0, root)
        for name in ("pyserini", "pyserini.search", "pyserini.search.lucene"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["pyserini.search.lucene"].LuceneSearcher = Searcher
        try:
            import torch  # noqa: F401
        except ImportError:  # WebShop imports torch, but uses it only for images
            sys.modules["torch"] = types.ModuleType("torch")
    return root


def build_index():
    """Write the documents that the search index is built from.  Run once: python -m webshop.shop"""
    root = _install()
    from web_agent_site.engine.engine import load_products
    from web_agent_site.utils import DEFAULT_FILE_PATH
    products, *_ = load_products(filepath=DEFAULT_FILE_PATH, num_products=PRODUCTS, human_goals=False)
    out = os.path.join(root, "search_engine", "indexes_1k")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "documents.jsonl"), "w", encoding="utf-8") as f:
        for p in products:
            options = ", and ".join(f"{k}: {', '.join(v)}" for k, v in p.get("options", {}).items())
            text = " ".join([p["Title"], p["Description"], p["BulletPoints"][0], options]).lower()
            f.write(json.dumps({"id": p["asin"], "contents": text, "product": p}) + "\n")
    print(f"{len(products)} products -> {out}")


def make_env():
    """A fresh environment.  Seeding makes prices and price limits the same every time, which exact replay needs."""
    _install()
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
    with _LOCK:
        random.seed(ENV_SEED)
        return WebAgentTextEnv(observation_mode="text", num_products=PRODUCTS, human_goals=0)


if __name__ == "__main__":
    build_index()
