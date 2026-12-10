# colabfold-cpp

The host C++ shared by the native ports, colabfold-cuda (NVIDIA) and colabfold-metal (Apple). Both carry this repository
as a git subtree at `cpp/`, so there is one copy of it.

- `featurise/` - the featurisers: a job JSON in, each port's input out, for AlphaFold 3 and the models built on it
  (Boltz-2, Chai-1, IntelliFold-2, Mol-1, OpenBind-0, OpenDDE, Protenix-2, RoseTTAFold3), AlphaFold 2, ESMFold2 and
  BioEmu2, plus the weight fetcher and the MMseqs2 search client. Each featuriser is held to its model's own genuine
  featuriser, and byte for byte to LocalFold's JavaScript twin (shared/ in sokrypton/localfold).
- `featurise/chem.h`, `canon_rank.h` - SMILES parsing, distance-geometry conformers and RDKit's canonical atom ranking,
  written without RDKit and gated against it.
- `rfd4p/` - RFdiffusion-style design inputs; `af3/`, `bioemu2/` - host sources shared by the ports' builds.

Build it through a port: `bash build.sh featurise` in colabfold-cuda or colabfold-metal (g++ -std=c++17 -O2
-ffp-contract=off, no other dependency).

For annotated inputs, AF3-family, ESMFold2, AF2 and BioEmu2 job JSON may carry two separate
chain-ID maps: `residueNumbering` controls authored output residue labels and
`modelResidueNumbering` controls model positional features. Each value is an
increasing list of positive residue numbers with one entry per sequence residue.
Without a model map, positions are dense sequence indices. Templates, alignments
and `bondedAtomPairs` always address sequence positions.

Run the CPU numbering regression with an annotated job containing the chemistry
and conditioning to exercise:

    python cpp/featurise/numbering_gate.py --job input.json --ccd components.cif --family af3

Use `--fold-bundle PATH` instead of `--family` for ESMFold2. The gate verifies all
numeric features, authored atom/LINK labels, dense defaults and explicit model gaps. AF2 and
BioEmu2 have a corresponding gate:

    python cpp/featurise/numbering_extra_gate.py --ccd components.cif --af2-weights /weights/model_1_ptm --out /tmp/numbering-check

AF2 exports `output_residue_index` separately from model positions. BioEmu2's
confidence template retains full chain/component/atom identities and declared
bonds for mmCIF output, without PDB's chain-ID or component-name truncation.



## JSON and annotated-CIF files

The common featurizer also handles LocalFold's path-based input and output
boundary, without Python or JAX dependencies:

```sh
featurise prepare-input --input=input.cif --out=prepared --family=alphafold3 --ccd=components.cif
featurise af3-featurise features --job=prepared/job.json --no-weights --family=af3 --ccd=components.cif
# After native inference writes prediction_model.cif and its confidence files:
featurise finalize-output --input=prepared/job.json --out=prediction_model.cif --family=alphafold3
```

The wheel's `cf-fetch` accepts the same `prepare-input` and `finalize-output`
commands. Preparation resolves file-backed MSAs, template CIFs and user CCDs
relative to the source file. Structural CIFs use the existing RFD4 CIF reader
and emit the existing job dialect with authored topology. JSON-mode CIFs carry
a complete JSON request in `_folding_input` (version 1); structural controls
supply MSAs, templates and supported constraints through that same category.
Coordinate annotations become sparse protein templates. AF2 permits one
combined template per chain; ESMFold2 and BioEmu2 refuse coordinate templates.

Null search requests and template-hit search files require a separate search
pipeline and are refused here. All native entrypoints reject typed coordination
rather than reinterpreting it as covalent. Bond orders remain publication
metadata under each model's existing feature policy. Custom CCD stereo must
agree with complete, representable reference geometry. Publication retains
emitted atoms/coordinates/edges and validates their identities before writing.

`--prepared=/path/to/prepared_input.cif` selects the published structural
reference path. File-backed controls are resolved before publication. BioEmu2
exports its expected topology alongside the existing confidence template;
finalization writes the vendor physicality report without changing coordinates.
`BIOEMU2_PHYSICALITY` selects the same four presets as LocalFold's checker.

CPU boundary regressions (no weights or GPU):

```sh
LOCALFOLD_TEST_NATIVE=/absolute/path/to/featurise python3 featurise/folding_input_test.py
c++ -std=c++17 -O2 -ffp-contract=off featurise/bioemu2_physicality_test.cpp -o /tmp/bioemu2_physicality_test
node featurise/bioemu2_physicality_test.mjs /path/to/localfold /tmp/bioemu2_physicality_test
```

The Node command is a differential test against LocalFold's unchanged reference;
the native production path does not require Node.


## Working on it from a port

Edit `cpp/` in either port as usual, then send the change here and bring it into the other port:

    git subtree push --prefix=cpp https://github.com/sokrypton/colabfold-cpp.git main   # from the port you edited
    git subtree pull --prefix=cpp https://github.com/sokrypton/colabfold-cpp.git main --squash   # in the other

Each port's `dev/check_cpp.sh` fails when its `cpp/` differs from this repository's main.
