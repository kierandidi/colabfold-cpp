"""CPU declared-bond regressions; LOCALFOLD_TEST_NATIVE names the common binary."""
import copy
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from af2_topology_test import entries, integers

BINARY = Path(os.environ.get('LOCALFOLD_TEST_NATIVE', Path(__file__).with_name('featurise'))).absolute()
LINEAGE = ('protenix2', 'mol1', 'opendde', 'opendde_v2')


def request(sequence='CC', atoms=('SG', 'SG'), positions=(1, 2), topology=False):
    job = dict(name='bonds', dialect='alphafold3', version=4, modelSeeds=[7],
               sequences=[{'protein': dict(id='A', sequence=sequence, unpairedMsa='', pairedMsa='', templates=[])}],
               bondedAtomPairs=[[['A', 1, atoms[0]], ['A', 2, atoms[1]]]],
               modelResidueNumbering={'A': list(positions)},
               residueNumbering={'A': [101, 109]})
    if topology:
        job.update(_bondsAreTopology=True, bondedAtomTypes=['covale'], bondedAtomOrders=['sing'])
    return job


class Af3BondPolicyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binary = self.root / 'af3-featurise'
        self.binary.symlink_to(BINARY)
        self.serial = 0

    def export(self, job, family, error=None):
        self.serial += 1
        path = self.root / str(self.serial)
        path.mkdir()
        source = path / 'job.json'
        source.write_text(json.dumps(job))
        command = [str(self.binary), str(path), '--no-weights', '--wide-tokens',
                   f'--family={family}', f'--job={source}', '--seed=7']
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse((path / 'model.idx').exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return entries(path)

    def edge(self, features, expected):
        kind, data = features.get('batch.bondMatrix', ('t', bytes(16)))
        self.assertEqual(kind, 't')
        matrix = struct.unpack('<' + 'f' * (len(data) // 4), data)
        self.assertEqual(matrix, (0, expected, expected, 0))

    def test_intellifold_connections_and_implicit_backbone(self):
        for topology in (False, True):
            with self.subTest(topology=topology):
                self.edge(self.export(request(topology=topology), 'intellifold2'), 1)
                canonical = request(atoms=('C', 'N'), topology=topology)
                self.edge(self.export(canonical, 'intellifold2'), 0 if topology else 1)
                canonical['modelResidueNumbering']['A'] = [1, 5]
                self.edge(self.export(canonical, 'intellifold2'), 1)

    def test_openbind_atomizes_only_annotated_nonbackbone_links(self):
        plain = self.export(request(), 'openbind0')
        self.edge(plain, 0)
        linked = self.export(request(topology=True), 'openbind0')
        self.assertEqual(len(integers(linked, 'batch.residueIndex')), 12)
        dense = int(linked['batch.dense'][1][0])
        chars = integers(linked, 'batch.refAtomNameChars')
        names = [''.join(chr(v + 32) for v in chars[4*t*dense:4*t*dense+4]).strip() for t in range(12)]
        a, b = [i for i, name in enumerate(names) if name == 'SG']
        matrix = struct.unpack('<144f', linked['batch.bondMatrix'][1])
        self.assertEqual((matrix[12*a+b], matrix[12*b+a]), (1, 1))
        self.edge(self.export(request(atoms=('C', 'N'), topology=True), 'openbind0'), 0)
        nucleic = request(atoms=("O5'", 'P'), topology=True)
        nucleic['sequences'] = [{'dna': dict(id='A', sequence='AC')}]
        self.export(nucleic, 'openbind0', 'both endpoints must be atomized')

    def test_lineage_refuses_adjacent_noncanonical_links(self):
        for family in LINEAGE:
            for topology in (False, True):
                with self.subTest(family=family, topology=topology):
                    job = request(topology=topology)
                    self.export(job, family, 'non-backbone bond between adjacent polymer residues')
                    job['bondedAtomPairs'][0].reverse()
                    self.export(job, family, 'non-backbone bond between adjacent polymer residues')

    def test_lineage_keeps_model_gaps_and_interchain_links(self):
        for family in LINEAGE:
            with self.subTest(family=family):
                gap = request(positions=(1, 5), topology=True)
                features = self.export(gap, family)
                self.edge(features, 1)
                self.assertEqual(integers(features, 'batch.residueIndex'), (1, 5))
                gap['modelResidueNumbering']['A'] = [1, 2]
                gap['sequences'][0]['protein']['sequence'] = 'C'
                gap['sequences'].append({'protein': dict(id='B', sequence='C', unpairedMsa='', pairedMsa='', templates=[])})
                gap['modelResidueNumbering'] = {'A': [1], 'B': [1]}
                gap['residueNumbering'] = {'A': [101], 'B': [109]}
                gap['bondedAtomPairs'][0][1] = ['B', 1, 'SG']
                self.edge(self.export(gap, family), 1)

    def test_lineage_canonical_backbone_is_implicit(self):
        for family in LINEAGE:
            with self.subTest(family=family):
                job = request(atoms=('C', 'N'), topology=True)
                actual = self.export(job, family)
                self.edge(actual, 0)
                plain = copy.deepcopy(job)
                for key in ('bondedAtomPairs', 'bondedAtomTypes', 'bondedAtomOrders', '_bondsAreTopology'):
                    plain.pop(key)
                # Declared bonds can remove leaving atoms; consumed token adjacency is unchanged.
                control = self.export(plain, family)
                for key in ('batch.bondMatrix', 'batch.residueIndex', 'batch.aatype'):
                    self.assertEqual(actual.get(key), control.get(key))


if __name__ == '__main__':
    unittest.main()
