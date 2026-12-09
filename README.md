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
and `bondedAtomPairs` always address sequence positions. The annotated-CIF adapter
derives model positions from polymer bond topology, preserving real missing
segments without interpreting arbitrary authored labels as sequence gaps.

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


## Working on it from a port

Edit `cpp/` in either port as usual, then send the change here and bring it into the other port:

    git subtree push --prefix=cpp https://github.com/sokrypton/colabfold-cpp.git main   # from the port you edited
    git subtree pull --prefix=cpp https://github.com/sokrypton/colabfold-cpp.git main --squash   # in the other

Each port's `dev/check_cpp.sh` fails when its `cpp/` differs from this repository's main.
