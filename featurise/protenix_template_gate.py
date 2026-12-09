"""Check consumed Protenix/Mol template padding and class order on a supplied job.

The job must have a template on its first protein and another untemplated chain.
Only CPU features are produced. Seed and all supplied chemistry stay fixed.
"""
import argparse
import array
import copy
import json
from pathlib import Path
import subprocess


def read_export(path):
    idx = {p[1]: p[2:] for line in (path / 'model.idx').read_text().splitlines()
           if (p := line.split())}
    def read(name, code):
        offset, count = map(int, idx[name])
        result = array.array(code)
        with (path / 'model.bin').open('rb') as f:
            f.seek(4 * offset)
            result.fromfile(f, count)
        return result
    return idx, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--ccd', required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original = json.loads(args.job.read_text())
    remap = list(range(21)) + [31, 21, 22, 23, 24, 26, 27, 28, 29, 25]
    reports = []
    for family in ('protenix2', 'mol1'):
        for count in (0, 1, 2):
            job = copy.deepcopy(original)
            chain = job['sequences'][0]['protein']
            chain['templates'] = chain['templates'][:1] * count
            dest = args.out / f'{family}-{count}'
            dest.mkdir()
            path = dest / 'job.json'
            path.write_text(json.dumps(job))
            with (dest / 'export.log').open('w') as log:
                subprocess.run([args.binary, str(dest), f'--job={path}', f'--ccd={args.ccd}',
                                f'--family={family}', '--no-weights', '--seed=1'],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            idx, read = read_export(dest)
            n = int(idx['batch.tokens'][0])
            asym = read('batch.asymId', 'i')
            slot = 0
            for k in range(int(idx['template.passes'][0])):
                repeat = int(idx[f'template.{k}.repeat'][0])
                types = read(f'template.{k}.aatype', 'i')
                inds = read(f'template.{k}.featuresIdx', 'i')
                vals = read(f'template.{k}.featuresVal', 'f')
                width = int(idx[f'template.{k}.featuresK'][0])
                for _ in range(repeat):
                    for t in range(n):
                        if slot == 0 and (count == 0 or asym[t] != asym[0]):
                            assert types[t] == 21, (family, count, slot, t, types[t])
                        elif slot >= count or (slot > 0 and asym[t] != asym[0]):
                            assert types[t] == 0, (family, count, slot, t, types[t])
                    for i in range(n):
                        for j in range(n):
                            at = (i * n + j) * width
                            row = {inds[q]: vals[q] for q in range(at, at + width) if inds[q] >= 0}
                            for start, token in ((40, j), (72, i)):
                                active = [col - start for col, value in row.items()
                                          if start <= col < start + 32 and value != 0]
                                assert active == [remap[types[token]]], (family, count, slot, i, j, active)
                    slot += 1
            assert slot == 4
            reports.append({'family': family, 'real_templates': count, 'slots': slot, 'tokens': n})
            (args.out / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports))


if __name__ == '__main__':
    main()
