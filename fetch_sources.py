"""Fetch CC0 / CC BY graphic-design images from Openverse.

  python fetch_sources.py meta [large]  # query the API (large: the second, large-only round), cache pages in raw/meta (anonymous limit: 1000 requests a day)
  python fetch_sources.py images  # download every kept image to raw/img, write raw/sources.jsonl
  python fetch_sources.py images local  # same list from the files already on disk
"""
import hashlib, io, json, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

UA = {"User-Agent": "lvw-coversr-dataset/0.1 (https://github.com/Gitguy268/lvw-coversr)"}
META, IMG = Path("raw/meta"), Path("raw/img")
LOCAL_ONLY = "local" in sys.argv  # `images local`: list what is already downloaded, fetch nothing
HELD_OUT = "heldout" in sys.argv  # `images heldout`: fetch only missing ≥1200 px eval/dev candidates


def wiki_thumb(url):
    """Wikimedia's standard 1920 px thumbnail: a fraction of the bytes of a multi-megapixel original."""
    m = re.match(r"(https://upload\.wikimedia\.org/wikipedia/commons)/(\w/\w\w)/([^/]+)$", url)
    if not m or not re.search(r"\.(jpe?g|png)$", url, re.I):
        return url
    return f"{m[1]}/thumb/{m[2]}/{m[3]}/1920px-{m[3]}"
QUERIES = [
    "poster", "vintage poster", "travel poster", "gig poster", "concert poster", "event poster", "festival poster",
    "poster design", "minimalist poster", "swiss style poster", "art deco poster", "psychedelic poster", "bauhaus",
    "screen print", "silkscreen", "risograph", "letterpress", "linocut", "woodcut print", "typography", "lettering",
    "type specimen", "hand lettering", "graphic design", "flat illustration", "vector illustration", "illustration",
    "vector art", "digital illustration", "pattern design", "geometric art", "abstract art", "pop art", "halftone",
    "collage art", "infographic", "flyer", "zine", "sticker design", "badge design", "label design", "icon set",
    "paper cut art", "propaganda poster", "public service poster",
]
# Second round, large only: the first round gave too few flat-art pictures of 1200 px and up for the eval set.
QUERIES_LARGE = [
    "diagram", "botanical illustration", "engraving", "woodblock print", "ukiyo-e", "lithograph", "logo", "icon",
    "clipart", "calligraphy", "chart", "emblem", "banner", "cartoon", "drawing", "line art", "pixel art",
    "pictogram", "ornament", "art nouveau", "advertisement", "book illustration", "map illustration", "vector graphic",
    "flag", "scientific illustration", "children's book illustration", "screenprint poster", "event flyer", "lettering design",
]
# Covers, film posters and franchise art turn up wrongly tagged CC; never take them.
BLOCK = re.compile(r"\b(album|cover|covers|record|records|vinyl|sleeve|lp|cd|ep|single|movie|film|dvd|disney|marvel|"
                   r"star ?wars|pokemon|nintendo|manga|anime|comic|comics|batman|superman|netflix|hbo|beatles)\b", re.I)


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:
            code = getattr(e, "code", 0)
            if attempt == 3 or code in (400, 401, 403, 404, 410):
                raise
            wait = int(e.headers.get("Retry-After", 0) or 0) if code == 429 else 0
            time.sleep(max(wait, 5 * (attempt + 1)))


def _meta_query(job):
    q, size = job
    for page in range(1, 7):
        f = META / f"{q.replace(' ', '_')}-{size or 'any'}-{page}.json"
        if not f.exists():
            args = {"q": q, "license": "cc0,by", "page_size": 20, "page": page, "mature": "false"}
            if size:
                args["size"] = size
            try:
                f.write_bytes(get("https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(args)))
            except Exception as e:
                print("stop", q, size, page, e, flush=True)
                return
        n = len(json.loads(f.read_text())["results"])
        print(q, size or "any", page, n, flush=True)
        if n < 20:
            return


def meta():
    META.mkdir(parents=True, exist_ok=True)
    if "large" in sys.argv:
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(_meta_query, [(q, "large") for q in QUERIES_LARGE]))
        return
    # The API takes ~10 s a page; 6 at a time stays under the 100-a-minute burst limit.
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(_meta_query, [(q, s) for q in QUERIES for s in ("", "large")]))


def kept_records():
    seen = {}
    for f in sorted(p for p in META.glob("*.json") if not p.name.startswith("._")):
        for r in json.loads(f.read_text()).get("results", []):
            text = " ".join([r.get("title") or "", " ".join(t["name"] for t in r.get("tags") or [])])
            if r["id"] in seen or BLOCK.search(text) or r.get("license") not in ("cc0", "by"):
                continue
            if min(r.get("width") or 9999, r.get("height") or 9999) < 512:
                continue
            seen[r["id"]] = {k: r.get(k) for k in ("id", "title", "creator", "creator_url", "license", "license_version",
                                                    "license_url", "url", "foreign_landing_url", "provider", "source", "width", "height")}
    return list(seen.values())


def fetch_one(r):
    try:
        have = [f for f in IMG.glob(f"{r['id']}.*") if not f.name.startswith("._")]
        if not have and LOCAL_ONLY:
            return None
        if not have and HELD_OUT:
            from build_dataset import split_of
            if split_of(r) == "train" or min(r.get("width") or 0, r.get("height") or 0) < 1200:
                return None
        if have:
            data = have[0].read_bytes()
        elif r.get("provider") == "wikimedia" and int(r.get("width") or 0) > 1920:
            try:
                data = get(wiki_thumb(r["url"]))
            except Exception:
                data = get(r["url"])
        else:
            data = get(r["url"])
        im = Image.open(io.BytesIO(data))
        im.load()
        if min(im.size) < 512:
            return None
        out = IMG / f"{r['id']}.{(im.format or 'img').lower()}"
        out.write_bytes(data)  # original bytes; resized later by build_dataset.py
        return {**r, "file": out.name, "width": im.size[0], "height": im.size[1], "sha256": hashlib.sha256(data).hexdigest()}
    except Exception as e:
        print("skip", r["id"], type(e).__name__, flush=True)
        return None


def images():
    IMG.mkdir(parents=True, exist_ok=True)
    recs = kept_records()
    print(len(recs), "records")
    # Wikimedia answers 429 to parallel downloads: one at a time there, 8 at a time elsewhere.
    wiki = [r for r in recs if r.get("provider") == "wikimedia"]
    rest = [r for r in recs if r.get("provider") != "wikimedia"]

    def slow(r):
        out = fetch_one(r)
        if not LOCAL_ONLY:
            time.sleep(0.5)  # 3 threads, about 6 requests a second at most
        return out

    with ThreadPoolExecutor(8) as ex, ThreadPoolExecutor(3) as one:
        a, b = ex.map(fetch_one, rest), one.map(slow, wiki)
        rows = [r for r in list(a) + list(b) if r]
    hashes, out = set(), []
    for r in rows:  # same bytes under two ids
        if r["sha256"] not in hashes:
            hashes.add(r["sha256"])
            out.append(r)
    Path("raw/sources.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(len(out), "images")


if __name__ == "__main__":
    {"meta": meta, "images": images}[sys.argv[1]]()
