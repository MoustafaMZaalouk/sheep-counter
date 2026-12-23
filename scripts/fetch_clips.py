"""Download the demo clips and their licence metadata from Wikimedia Commons.

The clips are CC-licensed real footage of sheep and goats. Attribution and licence for
each file is written to data/raw/SOURCES.json and repeated in the README.

    python scripts/fetch_clips.py
"""
import json
import os
import re
import urllib.parse
import urllib.request

UA = {"User-Agent": "sheep-counter/0.1 (research; contact: mmkz912002@gmail.com)"}
TITLES = [
    "File:SchafeImSchwarzwald.webm",           # dense flock walking a track (main demo)
    "File:Fårflock.webm",                      # sparse flock on a slope
    "File:DreibornerHochflächeSchafherde.webm",  # panning camera, flock walking past
    "File:Herding Trial Penning.webm",           # sheepdog trial, exactly 3 sheep (ground truth)
]
OUT = "data/raw"
GT_OUT = "data/gt"   # the ground-truth clip, kept apart from the demo footage


def api(params):
    params = dict(params, format="json")
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40))


def main():
    os.makedirs(OUT, exist_ok=True)
    data = api({"action": "query", "titles": "|".join(TITLES), "prop": "imageinfo",
                "iiprop": "url|size|extmetadata",
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription|Duration"})
    sources = {}
    for page in data["query"]["pages"].values():
        info = page.get("imageinfo", [{}])[0]
        if not info:
            continue
        em = info.get("extmetadata", {})

        def clean(key):
            return re.sub("<[^>]+>", "", em.get(key, {}).get("value", "")).strip()

        name = page["title"][5:].replace(" ", "_")
        sources[name] = {
            "title": page["title"],
            "page": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(page["title"]),
            "url": info["url"],
            "license": clean("LicenseShortName"),
            "license_url": clean("LicenseUrl"),
            "author": clean("Artist"),
            "description": clean("ImageDescription")[:400],
        }
        if "Herding" in name:
            os.makedirs(GT_OUT, exist_ok=True)
            dest = os.path.join(GT_OUT, "penning1.webm")
        else:
            dest = os.path.join(OUT, name)
        if not os.path.exists(dest):
            print("downloading", name)
            req = urllib.request.Request(info["url"], headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
                fh.write(r.read())
    with open(os.path.join(OUT, "SOURCES.json"), "w") as fh:
        json.dump(sources, fh, ensure_ascii=False, indent=1)
    for name, meta in sources.items():
        print("%-40s %-12s %s" % (name, meta["license"], meta["author"][:40]))


if __name__ == "__main__":
    main()
