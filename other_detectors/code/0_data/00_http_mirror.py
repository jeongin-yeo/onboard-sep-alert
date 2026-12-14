"""Walk an Apache-style HTTP directory listing to write a file inventory CSV (url, size) and optionally mirror those files to disk.
Apache 디렉터리 목록(CDAWeb, NCEI 등)을 재귀로 훑어 파일 목록·크기를 만들고(inventory), 원하면 그대로 내려받는다(mirror).
Usage (from other_detectors/):
  python code/0_data/00_http_mirror.py inventory <url/> <out.csv> [--match REGEX]
  python code/0_data/00_http_mirror.py mirror <inventory.csv> <dest_dir> [--strip <url prefix>] [--workers N]
이미 있고 비어 있지 않은 파일은 건너뛴다(크기는 비교하지 않는다). 요청 사이 0.1 s 쉰다.
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import csv
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROW = re.compile(r'<a href="([^"?][^"]*)">[^<]*</a>\s*</td>\s*<td[^>]*>\s*([0-9]{4}-[0-9]{2}-[0-9]{2}\s+[0-9:]+)\s*</td>\s*<td[^>]*>\s*([0-9.]+[KMGT]?|-)\s*<', re.I)
ROW_PRE = re.compile(r'<a href="([^"?][^"]*)">[^<]*</a>\s+(\d{2}-\w{3}-\d{4} \d{2}:\d{2}|\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s+([0-9.]+[KMGT]?|-)', re.I)
UNIT = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}


def get(url, tries=3):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5)


def listing(url):
    html = get(url).decode("utf-8", "replace")
    out = []
    for rx in (ROW, ROW_PRE):
        for href, _, size in rx.findall(html):
            if href.startswith("/") or href.startswith("..") or href.startswith("http"):
                continue
            out.append((href, size))
        if out:
            break
    if not out:   # 크기 없는 목록
        out = [(h, "-") for h in re.findall(r'href="([^"?/][^"]*)"', html) if not h.startswith("http")]
    return out


def size_bytes(s):
    if s in ("-", ""):
        return None
    m = re.match(r"([0-9.]+)([KMGT]?)", s)
    return int(float(m.group(1)) * UNIT[m.group(2)])


def inventory(root, out_csv, match=None):
    rx = re.compile(match) if match else None
    rows, stack = [], [root]
    while stack:
        u = stack.pop()
        try:
            items = listing(u)
        except Exception as e:
            print("list failed", u, e, flush=True)
            continue
        for href, size in items:
            full = urllib.parse.urljoin(u, href)
            if href.endswith("/"):
                stack.append(full)
            elif rx is None or rx.search(full):
                rows.append((full, size_bytes(size)))
        time.sleep(0.1)
    rows.sort()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "approx_bytes"])
        w.writerows(rows)
    tot = sum(b or 0 for _, b in rows)
    print(f"{root}: {len(rows)} files, approx {tot / 1e9:.2f} GB", flush=True)
    return rows


def mirror(inv_csv, dest, strip=None, workers=1):
    """workers > 1 이면 동시 연결(CDAWeb 큰 파일 수천 개는 한 연결로는 하루 넘게 걸린다). .part 로 받아 이름을 바꾼다."""
    from concurrent.futures import ThreadPoolExecutor
    dest = Path(dest)
    with open(inv_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    strip = strip or ""
    jobs = []
    for r in rows:
        u = r["url"]
        rel = u[len(strip):] if strip and u.startswith(strip) else urllib.parse.urlparse(u).path.lstrip("/")
        p = dest / urllib.parse.unquote(rel)
        if not (p.exists() and p.stat().st_size > 0):
            jobs.append((u, p))

    def one(job):
        u, p = job
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp = p.with_name(p.name + ".part")
            tmp.write_bytes(get(u))
            tmp.replace(p)
            return True
        except Exception as e:
            print("fail", u, e, flush=True)
            return False
        finally:
            time.sleep(0.1)

    n = 0
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for ok in ex.map(one, jobs):
            n += ok
            if n and n % 200 == 0 and ok:
                print(n, "downloaded of", len(jobs), flush=True)
    print("done", n, "new files", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k: a[a.index(k) + 1] if k in a else None
    if a[0] == "inventory":
        inventory(a[1], a[2], opt("--match"))
    else:
        mirror(a[1], a[2], opt("--strip"), int(opt("--workers") or 1))
