import json
import urllib.parse
import urllib.request

UA = {'User-Agent': 'SheepCountResearch/1.0 (mmkz912002@gmail.com)'}


def api(p):
    p = dict(p)
    p['format'] = 'json'
    u = 'https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p)
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40))


terms = ['cows walking filemime:video/webm', 'cattle crossing road filemime:video/webm',
         'cows road filemime:video/webm', 'cattle herd walking filemime:video/webm',
         'cows field walking filemime:video/webm', 'Kühe filemime:video/webm',
         'vacas filemime:video/webm', 'horses walking filemime:video/webm',
         'goats crossing filemime:video/webm', 'cattle drive filemime:video/webm',
         'cows crossing filemime:video/webm', 'sheep walking road filemime:video/webm']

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
rows = []
for i in range(0, len(titles), 20):
    d = api({'action': 'query', 'titles': '|'.join(titles[i:i + 20]), 'prop': 'imageinfo',
             'iiprop': 'url|size|extmetadata', 'iiextmetadatafilter': 'LicenseShortName'})
    for pid, pg in d.get('query', {}).get('pages', {}).items():
        ii = (pg.get('imageinfo') or [{}])[0]
        if 'size' not in ii:
            continue
        rows.append((ii['size'] / 1e6, ii.get('extmetadata', {}).get('LicenseShortName', {}).get('value', '?'),
                     pg['title'][5:], ii['url']))
rows.sort()
print('n=%d' % len(rows))
for mb, lic, title, url in rows:
    if mb < 120:
        print('%7.1fMB %-14s %s' % (mb, lic[:14], title))
