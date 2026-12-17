"""Use fixed reference data by default. Fetch updates only on request."""
import gzip
import json
from pathlib import Path

import requests

ARCHIVE = Path(__file__).resolve().parents[1] / 'reference' / 'berlin-allotments.json.gz'
SERVERS = ('https://overpass-api.de/api/interpreter',
           'https://overpass.private.coffee/api/interpreter')


def validate(data):
    if not isinstance(data, dict) or data.get('remark') or not data.get('elements'):
        raise ValueError('No complete allotment response')
    if not any(el.get('geometry') or el.get('members') for el in data['elements']):
        raise ValueError('Missing allotment geometry')
    return data


def boundaries(bounds, refresh=False):
    if not refresh:
        with gzip.open(ARCHIVE, 'rt') as f:
            return validate(json.load(f))
    west, south, east, north = bounds
    box = f'({south},{west},{north},{east})'
    query = ('[out:json][timeout:120];('
             f'way["landuse"="allotments"]{box};relation["landuse"="allotments"]{box};'
             ');out geom;')
    for url in SERVERS:
        try:
            reply = requests.get(url, params={'data': query}, timeout=150,
                                 headers={'User-Agent': 'blind-spot-observatory-prototype'})
            reply.raise_for_status()
            return validate(reply.json())
        except (requests.RequestException, ValueError) as exc:
            print(f'Overpass failed at {url}: {exc}')
    raise RuntimeError('Could not refresh allotments. Omit --refresh for the fixed reference.')
