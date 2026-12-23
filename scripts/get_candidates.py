import json
import os
import re
import subprocess
import urllib.parse
import urllib.request

UA = {'User-Agent': 'SheepCountResearch/1.0 (mmkz912002@gmail.com)'}
TITLES = [
    'File:Ovejas en Hortigüela.webm',
    'File:Rebaño de ovejas en la Isla del Sol.webm',
    'File:Sheeps near Elbe river.webm',
    'File:Schafe an der Maas 01.webm',
    'File:Brebis-ANEO.webm',
    'File:Sheep - petting zoo kanagawa - 2023 June 25.webm',
    'File:River Coln sheep meadow Yanworth Chedworth Gloucestershire no sound.webm',
    'File:Schafe Rofenache unterhalb Hochjochhospiz.webm',
]
OUT = 'data/cand'


def api(p):
    p = dict(p)
    p['format'] = 'json'
    u = 'https://commons.wikimedia.org/w/api.php?' + urllib.parse.urlencode(p)
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40))


os.makedirs(OUT, exist_ok=True)
d = api({'action': 'query', 'titles': '|'.join(TITLES), 'prop': 'imageinfo',
         'iiprop': 'url|size|extmetadata',
         'iiextmetadatafilter': 'LicenseShortName|LicenseUrl|Artist|ImageDescription'})
meta = {}
for pg in d['query']['pages'].values():
    ii = (pg.get('imageinfo') or [{}])[0]
    if 'url' not in ii:
        print('MISSING', pg.get('title'))
        continue
    em = ii.get('extmetadata', {})

    def clean(k):
        return re.sub('<[^>]+>', '', em.get(k, {}).get('value', '')).strip()

    name = pg['title'][5:].replace(' ', '_')
    meta[name] = {'title': pg['title'], 'url': ii['url'], 'license': clean('LicenseShortName'),
                  'license_url': clean('LicenseUrl'), 'artist': clean('Artist'),
                  'desc': clean('ImageDescription')[:300],
                  'page': 'https://commons.wikimedia.org/wiki/' + urllib.parse.quote(pg['title'])}
    dest = os.path.join(OUT, name)
    if not os.path.exists(dest):
        req = urllib.request.Request(ii['url'], headers=UA)
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, 'wb') as fh:
            fh.write(r.read())

json.dump(meta, open(os.path.join(OUT, 'SOURCES.json'), 'w'), ensure_ascii=False, indent=1)
for name in meta:
    p = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'format=duration:stream=width,height,r_frame_rate', '-of', 'json',
                        os.path.join(OUT, name)], capture_output=True, text=True)
    try:
        j = json.loads(p.stdout)
        dur = float(j['format']['duration'])
        w = j['streams'][0]['width']
        h = j['streams'][0]['height']
    except Exception:
        dur, w, h = -1, 0, 0
    print('%6.1fs %4dx%-4d %-13s %s' % (dur, w, h, meta[name]['license'][:13], name))
