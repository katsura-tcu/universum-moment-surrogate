"""Merge the three evidence tables; fail on missing rows or duplicate identifiers."""
import argparse
import sys
from common import read, save

parser = argparse.ArgumentParser()
parser.add_argument('--new-only', action='store_true', help='Skip the historical S16 audit.')
options = parser.parse_args()
tables = [('equation_summary.csv', 10), ('gradient_summary.csv', 8)]
if not options.new_only:
    tables.append(('s16_summary.csv', 3))
rows = []
for name, expected in tables:
    part = read(name)
    if len(part) != expected:
        raise ValueError((name, len(part), expected))
    rows.extend(part)
if len(set(r['Check ID'] for r in rows)) != len(rows):
    raise ValueError('Duplicate IDs or nonempty author field')
save('verification_summary.csv', rows)
print('verification_summary.csv', len(rows), 'rows')
sys.exit(int(any(r['Outcome'] not in ('pass', 'recorded only', 'records match') for r in rows)))
