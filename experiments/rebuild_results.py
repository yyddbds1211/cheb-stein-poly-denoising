"""Reconstruct the seven numerical tables and the data behind Figures 2 to 5."""
import csv
import json
import re
import pymupdf
import bind_v9_ieee_access as b
from check_numeric import verify_tables, extract_rows
from plot_v9_ieee_access import make

EXPECTED = b.ROOT / 'expected'
PAIRED = b.EX / 'r3_paired' / 'results'
HEADERS = {
    'tabtime': 'Precision|Shape|Gram ms|Edge ms|Probes ms|Score ms|VP ms|Calibration ms|Share %|Apply ms|Total ms|P95 ms|BBP ms|Speedup',
    'tabreal': 'Shape|Spectrum|Trials|RIE|CS|BBP|Oracle BBP|Oracle LW|SLQ|RIE gap %|RIE difference x 1e5|Family',
    'tabnoise': 'Spectrum|v|RIE|CS|Oracle BBP|Oracle LW|Oracle BBP ratio|Oracle LW ratio',
    'tabpaired': 'Input|C16 apply speedup|C16 total speedup|CS total speedup|C16 relative MSE change %',
    'tabmimo': 'Shape|v|Noise|Genie|CS|BBP|Oracle BBP|LW|Genie gap %|BBP difference x 1e5|Speedup',
    'tablaw': 'Case|Max noise spectral norm|Genie|RIE|CS|BBP',
    'tabridge': 'Q|Floor condition number|Ridge condition number|Paired difference x 1e5',
}
CHARTS = ('hardware', 'calibration', 'noise_sweep', 'boundaries')


def read(path):
    return json.loads(path.read_bytes())


def export_tables(tables):
    folder = b.FINAL / 'tables'
    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    for number, (key, header) in enumerate(HEADERS.items(), 1):
        rows = extract_rows(tables[key])
        columns = header.split('|')
        b.require(all(len(row) == len(columns) for row in rows), key)
        split = next((i for i, col in enumerate(columns) if 'difference x' in col.lower()), None)
        if split is not None:
            columns.insert(split + 1, 'Standard error x 1e5')
        with (folder / f'table_{number}.csv').open('w', encoding='utf-8', newline='') as fp:
            writer = csv.writer(fp)
            writer.writerow(columns)
            for i, row in enumerate(rows):
                if split is not None:
                    mean_and_error = row[split].split(r'\pm')
                    b.require(len(mean_and_error) == 2, key)
                    row[split:split+1] = mean_and_error
                if key == 'tabpaired':
                    row[0] = ('Real, three bands, ' + row[0]) if i < 6 else (row[0] + ', 3072 x 6144')
                cells = [re.sub(r'\\times10\^\{(-?\d+)\}', r'e\1', value.strip()) for value in row]
                writer.writerow([s.replace(r'\times', ' x') for s in cells])
        counts[key] = len(rows)
    b.dump(folder / 'formatted_rows.json', tables)
    return counts


def verify_charts(cases):
    folder = b.FINAL / 'figures'
    make(cases, folder)
    curves = points = 0
    for name in CHARTS:
        filename = f'data_{name}.json'
        actual = read(b.FINAL / 'audit' / filename)
        reference = read(EXPECTED / filename)
        b.require(actual == reference, f'Coordinates or labels differ for {name}')
        for panel in actual:
            for series in panel:
                if not str(series.get('label', '')).startswith('_'):
                    curves += 1
                    points += len(series['xy'])
        with pymupdf.open(folder / f'{name}.pdf') as doc:
            b.require(len(doc) == 1, name)
            for font in doc[0].get_fonts():
                b.require(font[2] != 'Type3' and font[1] != 'n/a', f'PDF font in {name}')
    b.require((curves, points) == (27, 166), 'Unexpected figure dimensions')
    return dict(figures=len(CHARTS), labeled_curves=curves, points=points)


def main():
    cases, design, hardware, sources = b.rawfiles()
    measurements = b.measurements(cases, design, hardware)
    tables = measurements.keys
    b.require(set(tables) == set(HEADERS), 'Unexpected table list')
    b.require(tables == read(EXPECTED / 'tables.json'), 'Formatted table differs from reference')
    primary = read(b.RES / 'colab_v9_a100_3k_verified.json')
    extended = read(b.RES / 'colab_v9_a100_80gb_ext.json')
    supplement = read(PAIRED / 'r3_stage2_supplement_a100.json')
    raw_cases = {**primary['cases'], **extended['cases']}
    notes = read(EXPECTED / 'timing_notes.json')
    count = verify_tables(tables, notes, supplement, raw_cases)
    # A changed measurement must fail the independent numerical checks.
    changed = dict(tables)
    changed['tabtime'] = changed['tabtime'].replace('1.83', '1.84', 1)
    b.require(changed != tables, 'Negative control did not change the timing')
    try:
        verify_tables(changed, notes, supplement, raw_cases)
    except ValueError as err:
        if 'Table1:' not in str(err):
            raise
    else:
        raise ValueError('Changed timing went undetected')
    rows = export_tables(tables)
    audit = b.FINAL / 'audit'
    b.dump(audit / 'intervals.json', measurements.claims)
    b.dump(audit / 'metrics.json', measurements.metrics)
    report = dict(tables=len(rows), rows=rows, checks_on_table_entries_and_notes=count,
                  timing_negative_control='PASS', primary_source_hashes=len(sources),
                  **verify_charts(cases))
    b.dump(audit / 'numerical_summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
