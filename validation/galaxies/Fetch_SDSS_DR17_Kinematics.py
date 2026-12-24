"""Fetch only public SDSS DR17 columns, without uploading local star identifiers."""
import argparse
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

URL = 'https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch'
COLUMNS = ('apogee_id', 'apstar_id', 'ra', 'dec', 'snr', 'extratarg', 'starflag', 'vhelio_avg',
           'vscatter', 'verr', 'gaiaedr3_source_id', 'gaiaedr3_pmra', 'gaiaedr3_pmdec',
           'gaiaedr3_pmra_error', 'gaiaedr3_pmdec_error')


def fetch(folder, bucket, lo, hi):
    path = folder/f'public_h{bucket}_{lo:03}_{hi:03}.csv'
    if path.exists():
        return
    columns = ','.join('s.'+c for c in COLUMNS)
    sql = (f'SELECT DISTINCT {columns} FROM apogeeStar s JOIN aspcapStar c ON s.apstar_id=c.apstar_id '
           f'WHERE s.ra>={lo} AND s.ra<{hi} AND s.extratarg=0 AND (CHECKSUM(s.apogee_id) & 7)={bucket} '
           'AND c.logg BETWEEN 0.75 AND 3.55')
    with urlopen(URL+'?'+urlencode(dict(cmd=sql, format='csv')), timeout=40) as response:
        body = response.read().decode('utf-8-sig')
    rows = list(csv.reader(io.StringIO(body)))
    if rows[:2] != [['#Table1'], list(COLUMNS)] or any(
            len(r)!=len(COLUMNS) or not lo<=float(r[2])<hi for r in rows[2:]):
        raise ValueError(f'Invalid or incomplete response for bucket {bucket} and RA {lo}–{hi}')
    path.write_text(body)
    print(bucket, lo, hi, len(rows)-2, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--buckets', nargs='+', type=int, choices=range(8), default=[0, 3])
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    slices = [(b, lo, lo+10) for b in sorted(set(args.buckets)) for lo in range(0, 360, 10)]
    with ThreadPoolExecutor(max_workers=6) as exe:
        list(exe.map(lambda key: fetch(args.folder, *key), slices))


if __name__ == '__main__':
    main()
