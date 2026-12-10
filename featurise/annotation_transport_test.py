"""Native preparation/publication tests with reordered predicted atom rows."""
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from folding_input_test import BINARY, CIF


def fields(text):
    tokens = shlex.split(text, comments=True)
    result, i = {}, 1
    while i < len(tokens):
        assert tokens[i] == 'loop_'
        i += 1
        columns = []
        while i < len(tokens) and tokens[i].startswith('_'):
            columns.append(tokens[i]); result[tokens[i]] = []; i += 1
        while i < len(tokens) and tokens[i] != 'loop_':
            for key in columns:
                result[key].append(tokens[i]); i += 1
    return result


def text(data):
    categories = {}
    for key, values in data.items():
        categories.setdefault(key.split('.')[0], {})[key] = values
    result = 'data_test\n'
    for category in categories.values():
        result += 'loop_\n' + '\n'.join(category) + '\n'
        result += ''.join(' '.join(shlex.quote(str(v)) for v in row) + '\n' for row in zip(*category.values()))
    return result


class AnnotationTransportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'input.cif'
        self.native = self.root / 'native'
        self.output = self.root / 'prediction.cif'

    def run_native(self, *args, error=None):
        result = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)

    def prepare(self, data, error=None):
        self.source.write_text(text(data))
        self.run_native('prepare-input', f'--input={self.source}', f'--out={self.native}', '--family=alphafold3', error=error)

    def annotated(self):
        data = fields(CIF)
        for name, values in {
            'condition_hotspot_1_atom': ['1'] + ['0'] * 8,
            'condition_rasa-binned_1_atom': ['3'] * 9,
            'condition_hbond_1_atom': ['1', '0', '0', '2', '0', '1', '0', '0', '2'],
            'condition_index-group_1_token': ['17'] * 9,
            'condition_cath-label_1_residue': ['2.60.40.x'] * 9,
            'condition_sequence-probability-ALA_1_residue': ['0.25'] * 5 + ['nan'] * 4,
            'condition_sequence-probability-GLY_1_residue': ['0.75'] * 5 + ['nan'] * 4,
        }.items():
            data['_atom_site.' + name] = values
        data.update({'_condition_distance_2_atom.idx0': ['0'],
                     '_condition_distance_2_atom.idx1': ['8'], '_condition_distance_2_atom.val0': ['16.25']})
        return data

    def prediction(self, missing=False):
        raw = {k: list(reversed(v)) for k, v in fields(CIF).items() if k.startswith('_atom_site.')}
        raw['_atom_site.label_asym_id'] = ['A'] * 9
        for axis in 'xyz':
            key = '_atom_site.Cartn_' + axis
            raw[key] = [str(float(v) + 10) for v in raw[key]]
        if missing:
            raw = {k: v[:-1] for k, v in raw.items()}
        self.output.write_text(text(raw))
        (self.root / 'prediction_confidences.json').write_text(json.dumps(dict(
            token_chain_ids=['A', 'A'], token_res_ids=[1, 2], pae=[[1, 2], [2, 1]], atom_plddts=[50] * len(raw['_atom_site.id']))))
        (self.root / 'prediction_summary_confidences.json').write_text('{}')
        return raw

    def test_passive_annotations_do_not_change_job_and_survive_reordering(self):
        self.prepare(fields(CIF))
        plain = json.loads((self.native / 'job.json').read_text())
        source = self.annotated()
        self.prepare(source)
        self.assertEqual(json.loads((self.native / 'job.json').read_text()), plain)
        raw = self.prediction()
        self.run_native('finalize-output', f'--input={self.native / "job.json"}', f'--out={self.output}')
        actual = fields(self.output.read_text())
        for key, values in source.items():
            if key.startswith('_atom_site.condition_'):
                self.assertEqual(actual[key], list(reversed(values)), key)
        self.assertEqual(actual['_condition_distance_2_atom.idx0'], ['8'])
        self.assertEqual(actual['_condition_distance_2_atom.idx1'], ['0'])
        self.assertEqual(actual['_condition_distance_2_atom.val0'], ['16.25'])
        for axis in 'xyz':
            self.assertEqual(actual['_atom_site.Cartn_' + axis], raw['_atom_site.Cartn_' + axis])

    def test_sparse_missing_endpoint_refuses_before_writes(self):
        source = fields(CIF)
        source.update({k: v for k, v in self.annotated().items() if k.startswith('_condition_distance')})
        self.prepare(source)
        self.prediction(missing=True)
        before = self.output.read_bytes()
        self.run_native('finalize-output', f'--input={self.native / "job.json"}', f'--out={self.output}', error='Sparse annotation endpoint is absent')
        self.assertEqual(self.output.read_bytes(), before)

    def test_unknown_condition_is_still_refused(self):
        source = fields(CIF)
        source['_atom_site.condition_unknown_1_atom'] = ['1'] * 9
        self.prepare(source, error='has no encoder')


if __name__ == '__main__':
    unittest.main()
