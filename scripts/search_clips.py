import json
import urllib.parse
import urllib.request

UA = {'User-Agent': 'SheepCountResearch/1.0 (mmkz912002@gmail.com)'}


def api(p):
    p = dict(p)
    p['format'] = 'json'
    u = 'https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p)
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40))


terms = ['sheep walking filemime:video/webm', 'lambs filemime:video/webm',
         'sheep flock filemime:video/webm', 'goats walking filemime:video/webm',
         'sheep road filemime:video/webm', 'herding sheep filemime:video/webm',
         'sheep field filemime:video/webm', 'Schafe filemime:video/webm',
         'ovejas filemime:video/webm', 'sheep crossing filemime:video/webm',
         'goat herd filemime:video/webm', 'sheep gate filemime:video/webm',
         'sheep pen filemime:video/webm', 'cattle walking filemime:video/webm',
         'sheep farm filemime:video/webm', 'sheep dog filemime:video/webm']

seen = {}
for q in terms:
    try:
        d = api({'action': 'query', 'list': 'search', 'srsearch': q, 'srnamespace': '6', 'srlimit': '20'})
    except Exception as e:
        print('ERR', q, e)
        continue
    for s in d.get('query', {}).get('search', []):
        seen.setdefault(s['title'], q)

titles = [t for t in seen if t.lower().endswith(('.webm', '.ogv', '.mp4'))]
print('candidates:', len(titles))
rows = []
for i in range(0, len(titles), 20):
    d = api({'action': 'query', 'titles': '|'.join(titles[i:i + 20]), 'prop': 'imageinfo',
             'iiprop': 'url|size|extmetadata',
             'iiextmetadatafilter': 'LicenseShortName|Duration'})
    for pid, pg in d.get('query', {}).get('pages', {}).items():
        ii = (pg.get('imageinfo') or [{}])[0]
        if not ii or 'size' not in ii:
            continue
        em = ii.get('extmetadata', {})
        try:
            dur = float(em.get('Duration', {}).get('value', -1))
        except Exception:
            dur = -1
        rows.append((dur, ii['size'] / 1e6, em.get('LicenseShortName', {}).get('value', '?'),
                     pg['title'][5:], ii['url']))
rows.sort()
for dur, mb, lic, title, url in rows:
    if 4 <= dur <= 45 and mb < 90:
        print('%6.1fs %7.1fMB %-14s %s' % (dur, mb, lic[:14], title))
