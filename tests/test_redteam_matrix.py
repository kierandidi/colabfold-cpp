"""Red-team hardening regression matrix for featurise/, rfd4p/featurise/, bioemu2/, and relax/."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _compile(src: Path, out: Path) -> Path:
    cmd = [
        "g++", "-std=c++20", "-O1", "-g1", "-pipe",
        "-fsanitize=address,undefined,float-cast-overflow", "-fno-omit-frame-pointer",
        f"-I{ROOT}", f"-I{ROOT / 'featurise'}", str(src), "-o", str(out), "-pthread", "-ldl",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"compile failed ({src}):\n{res.stderr}")
    return out


def _mp_str(s: str) -> bytes:
    b = s.encode()
    return (bytes([0xA0 | len(b)]) if len(b) < 32 else b"\xd9" + bytes([len(b)])) + b
def _mp_bin(b: bytes) -> bytes: return b"\xc4" + bytes([len(b)]) + b
def _mp_arr(xs: list[bytes]) -> bytes: return bytes([0x90 | len(xs)]) + b"".join(xs)
def _mp_map(ps: list[tuple[str, bytes]]) -> bytes: return bytes([0x80 | len(ps)]) + b"".join(_mp_str(k) + v for k, v in ps)
def _mp_int(v: int) -> bytes: return bytes([v]) if 0 <= v < 128 else b"\xd2" + struct.pack(">i", v)
def _mp_f64(v: float) -> bytes: return b"\xcb" + struct.pack(">d", v)


HELPER_CPP = r"""
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include "bioemu2/src/potentials_yaml.h"
#include "bioemu2/src/steer.h"
#include "featurise/bioemu2_features.h"
#include "featurise/boltz_pool.h"
#include "featurise/ccd.h"
#include "featurise/constraints.h"
#include "featurise/helico_contacts.h"
#include "featurise/job.h"
#include "featurise/templates.h"
#include "relax/relax.h"
#include "structure.h"

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const std::string mode = argv[1];
  try {
    if (mode == "yaml_reject") {
      std::ifstream in(argv[2], std::ios::binary);
      std::ostringstream ss; ss << in.rdbuf();
      auto specs = be2steer::potentialSpecs(be2steer::parseSimpleYaml(ss.str()));
      for (double t : {0.0, 0.5, 1.0})
        for (int g : be2steer::guidanceInterval(t, specs)) if (g < 1) return 3;
      return 0;
    }
    if (mode == "steer_nearpairs") {
      double x[6] = {0.0, 0.0, 0.0, 1e30, 0.0, 0.0};
      std::vector<int> elig = {1, 1};
      std::vector<std::pair<int, int>> pairs;
      be2steer::nearPairs(x, elig, 2, 10.0, pairs);
      if (!pairs.empty()) return 3;
      const double nan = std::numeric_limits<double>::quiet_NaN();
      double xm[9] = {0.0, 0.0, 0.0, nan, 0.0, 0.0, 1.0, 0.0, 0.0};
      std::vector<int> eligm = {1, 1, 1};
      pairs.clear();
      bool threwNan = false;
      try { be2steer::nearPairs(xm, eligm, 3, 10.0, pairs); } catch (const std::runtime_error&) { threwNan = true; }
      if (!threwNan) return 4;
      const double e = be2steer::Param::exponential(1.0, 5.0, 1e-20).at(0.5);
      if (!std::isfinite(e) || std::fabs(e - 3.0) > 1e-6) return 5;
      const double eExact = be2steer::Param::exponential(1.0, 9.0, 1.021651247531981).at(0.5);
      if (eExact != 4.0) return 7;
      be2steer::Spec giSp; giSp.kind = "distance";
      giSp.params["guidance_interval"] = be2steer::Param::exponential(1.0, 9.0, 1.021651247531981);
      auto gi = be2steer::guidanceInterval(0.5, {giSp});
      if (gi.size() != 1 || gi[0] != 4) return 8;
      // Exact integer boundary parity with base multiply-before-divide order: (1, 10, 2.505525936990736, 0.5) == 3.0.
      const double eMulOrder = be2steer::Param::exponential(1.0, 10.0, 2.505525936990736).at(0.5);
      if (eMulOrder != 3.0) return 15;
      be2steer::Spec giMulSp; giMulSp.kind = "distance";
      giMulSp.params["guidance_interval"] = be2steer::Param::exponential(1.0, 10.0, 2.505525936990736);
      auto giMul = be2steer::guidanceInterval(0.5, {giMulSp});
      if (giMul.size() != 1 || giMul[0] != 3) return 16;
      // High-alpha exponential boundaries: bit-identical double expm1 whenever finite (up to ~709.78).
      const double eHighExact = be2steer::Param::exponential(1.0, 217.0, 537.527840768416).at(0.99);
      if (!(eHighExact >= 2.0)) return 11;
      be2steer::Spec giHiSp; giHiSp.kind = "distance";
      giHiSp.params["guidance_interval"] = be2steer::Param::exponential(1.0, 217.0, 537.527840768416);
      auto giHi = be2steer::guidanceInterval(0.99, {giHiSp});
      if (giHi.size() != 1 || giHi[0] != 2) return 12;
      const double eNear709 = be2steer::Param::exponential(1.0, 1098.0, 700.0334460275225).at(0.99);
      if (!(eNear709 >= 2.0)) return 13;
      be2steer::Spec gi709Sp; gi709Sp.kind = "distance";
      gi709Sp.params["guidance_interval"] = be2steer::Param::exponential(1.0, 1098.0, 700.0334460275225);
      auto gi709 = be2steer::guidanceInterval(0.99, {gi709Sp});
      if (gi709.size() != 1 || gi709[0] != 2) return 14;
      const double eHi = be2steer::Param::exponential(1.0, 5.0, 1000.0).at(0.5);
      const double eLo = be2steer::Param::exponential(1.0, 5.0, -1000.0).at(0.5);
      if (!std::isfinite(eHi) || !std::isfinite(eLo)) return 9;
      {
        const double ref[3] = {1.0, 2.0, 0.1};
        bool tolThrew = false;
        try { (void)be2steer::geometryBounds(ref, 1e40, false); } catch (const std::exception&) { tolThrew = true; }
        if (!tolThrew) return 10;
      }
      be2steer::Spec sp; sp.kind = "distance";
      sp.params["guidance_weight"] = be2steer::Param::constant(1e40);
      bool threw = false;
      try { (void)be2steer::stepParameters(0.5, {sp}); } catch (const std::exception&) { threw = true; }
      return threw ? 0 : 6;
    }
    if (mode == "smiles_181") {
      auto g = lf::chem::parseSmiles(std::string(181, 'C'));
      if (g.atoms.size() != 181) return 3;
      auto comp = lf::chem::smilesComponent(std::string(181, 'C'), "LIG");
      if (comp.atoms.size() != 181) return 4;
      bool threw = false;
      try { (void)lf::chem::parseSmiles(std::string(4200, 'C')); } catch (const std::exception&) { threw = true; }
      return threw ? 0 : 5;
    }
    if (mode == "helico_ws") {
      auto b = lf::featuriseProtein("ACDEFGHIKLMN", lf::FeaturiseOptions{});
      (void)lf::helicoContactState(b, "blank.txt", "   \n", "");
      bool threw = false;
      try { (void)lf::helicoContactState(b, "overflow.txt", "4294967297 20\n", ""); }
      catch (const std::exception&) { threw = true; }
      return threw ? 0 : 3;
    }
    if (mode == "backbone_bonds") {
      lf::Component cys;
      cys.code = "CSO"; cys.parent = "CYS"; cys.oneLetter = "C"; cys.type = "L-PEPTIDE LINKING";
      cys.atoms = {
        {"N", 7, 0, false, false, 0, 0, 0, 0},
        {"CA", 6, 0, false, false, 1.4, 0, 0, 1},
        {"C", 6, 0, false, false, 2.5, 1, 0, 2},
        {"SG", 16, 0, false, false, 1.4, -1.5, 0, 3},
      };
      cys.bonds = {{0, 1, 1}, {1, 2, 1}, {1, 3, 1}};
      for (int modeVal : {1, 3}) {
        lf::FeaturiseOptions o;
        o.atomizedBackboneBonds = modeVal;
        o.declaredPolymerBonds = 1;
        o.modifications = {{0, 1, cys}, {0, 2, cys}};
        o.bonds = {{{0, 1, true, "SG"}, {0, 2, true, "SG"}, 1}};
        auto b = lf::featuriseProtein("CC", o);
        const int c1 = 2, sg1 = 3, n2 = 4, sg2 = 7;
        if (b.bondMatrix[(size_t)sg1 * b.tokens + sg2] != 1) return 3;
        // RF3 (mode 1) keeps the peptide bond alongside SG-SG; ESMFold2 (mode 3) lets a declared link supply its own endpoints.
        const int wantPeptide = modeVal == 1 ? 1 : 0;
        if (b.bondMatrix[(size_t)c1 * b.tokens + n2] != wantPeptide) return 4;
      }
      {
        lf::FeaturiseOptions o;
        o.atomizedBackboneBonds = 3;
        o.modifications = {{0, 1, cys}, {0, 2, cys}};
        auto b = lf::featuriseProtein("CC", o);
        const int c1 = 2, n2 = 4;
        if (b.bondMatrix[(size_t)c1 * b.tokens + n2] != 1) return 7;
      }
      lf::Component noC;
      noC.code = "NOC"; noC.parent = "ALA"; noC.oneLetter = "A"; noC.type = "L-PEPTIDE LINKING";
      noC.atoms = {{"N", 7, 0, false, false, 0, 0, 0, 0}, {"CA", 6, 0, false, false, 1.4, 0, 0, 1}};
      noC.bonds = {{0, 1, 1}};
      // RF3 (mode 1) skips missing C; ESMFold2 (mode 3) falls back to the span's first token.
      lf::FeaturiseOptions o1;
      o1.atomizedBackboneBonds = 1;
      o1.modifications = {{0, 1, noC}};
      auto b1 = lf::featuriseProtein("AA", o1);
      if (b1.bondMatrix[(size_t)0 * b1.tokens + 2] != 0) return 5;
      lf::FeaturiseOptions o2;
      o2.atomizedBackboneBonds = 3;
      o2.modifications = {{0, 1, noC}};
      auto b2 = lf::featuriseProtein("AA", o2);
      if (b2.bondMatrix[(size_t)0 * b2.tokens + 2] != 1) return 6;
      return 0;
    }
    if (mode == "ccd_charge") {
      auto mkCif = [](const std::string& q) {
        return "data_TST\n_chem_comp.id TST\nloop_\n"
               "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
               "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
               "C1 C " + q + " 0 0 0\n";
      };
      auto ok = lf::parseCcdComponent(mkCif("-1"));
      if (ok.atoms.size() != 1 || ok.atoms[0].charge != -1.0 || ok.graph.charges[0] != -1) return 3;
      for (const char* bad : {"1e40", "NaN", "Inf"}) {
        bool threw = false;
        try { (void)lf::parseCcdComponent(mkCif(bad)); } catch (const std::exception&) { threw = true; }
        if (!threw) return 4;
      }
      return 0;
    }
    if (mode == "long_regex_and_prop") {
      std::string big = "A" + std::string(80000, '9');
      if (lf::parseBond(big + " - A2").has_value()) return 3;
      if (lf::constraintEnd(big).has_value()) return 4;
      lf::bioemu2::Features f;
      f.atoms = 1;
      f.atomsPadded = 1;
      bool threw = false;
      try { lf::bioemu2::addPropagation(f, {0.0, 0.0, 0.0}, 1e36); }
      catch (const std::exception&) { threw = true; }
      if (!threw) return 5;
      // Non-empty x0 must be rejected when F.atoms == 0.
      lf::bioemu2::Features f0;
      f0.atoms = 0;
      f0.atomsPadded = 1;
      bool threwZero = false;
      try { lf::bioemu2::addPropagation(f0, {0.0, 0.0, 0.0}, 1.0); }
      catch (const std::exception&) { threwZero = true; }
      if (!threwZero) return 6;
      // Raw float32 overflow in x0 must be rejected before centering masks it to 0.
      bool threwRaw = false;
      try { lf::bioemu2::addPropagation(f, {1e100, 0.0, 0.0}, 1.0); }
      catch (const std::exception&) { threwRaw = true; }
      if (!threwRaw) return 7;
      // Valid control succeeds.
      lf::bioemu2::addPropagation(f, {1.0, 2.0, 3.0}, 1.0);
      return f.isDynamicsConditioned == 1 ? 0 : 8;
    }
    if (mode == "templates_cif_wrap") {
      const std::string cif =
          "data_t\nloop_\n"
          "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
          "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
          "_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
          "# comment inside loop\n\n"
          "ATOM 'O5'' ALA A 1\n"
          "  1.0 2.0 3.0\n"
          "# comment between rows\n"
          "ATOM CA ALA\n"
          "  A 1 4.0 5.0 6.0\n"
          "_other.tag val\n";
      auto atoms = lf::parseCifAtoms(cif);
      return (atoms.size() == 2 && atoms[0].name == "O5'" && atoms[0].z == 3.0 && atoms[1].name == "CA" && atoms[1].x == 4.0) ? 0 : 3;
    }
    if (mode == "relax_remark_and_wrap") {
      const std::string pdb =
          "REMARK 999 mentions _atom_site.Cartn_x in a comment\n"
          "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N\n"
          "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 50.00           C\nEND\n";
      auto s1 = omm_relax::readPdb(pdb);
      if (s1.chains.size() != 1 || s1.chains[0][0].atoms.size() != 2) return 3;
      const std::string cif =
          "data_w\nloop_\n"
          "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
          "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
          "_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
          "# comment\n\n"
          "ATOM N ALA A 1\n  0.0 0.0 0.0\n"
          "# another comment\n"
          "ATOM CA ALA A 1 1.458 0.0 0.0\n";
      auto s2 = omm_relax::readPdb(cif);
      if (s2.chains.size() != 1 || s2.chains[0][0].atoms.size() != 2) return 4;
      const std::string cifSemi =
          "data_s\nloop_\n"
          "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
          "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
          "_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
          "ATOM\n;CA\n; ALA A 1 1.0 0.0 0.0\n";
      auto s3 = omm_relax::readPdb(cifSemi);
      if (s3.chains.size() != 1 || s3.chains[0].size() != 1 || s3.chains[0][0].atoms.size() != 1) return 5;
      const auto& a3 = s3.chains[0][0].atoms[0];
      if (s3.chains[0][0].name != "ALA" || a3.name != "CA" || std::fabs(a3.x[0] - 0.1) > 1e-9) return 6;
      return 0;
    }
    if (mode == "relax_nonfinite_pdb") {
      const std::string pdb =
          "ATOM      1  N   ALA A   1         nan   0.000   0.000  1.00 50.00           N\nEND\n";
      (void)omm_relax::readPdb(pdb);
      return 0;
    }
    if (mode == "relax_nonfinite_cif") {
      const std::string cif =
          "data_b\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
          "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
          "_atom_site.Cartn_y\n_atom_site.Cartn_z\nATOM N ALA A 1 inf 0.0 0.0\n";
      (void)omm_relax::readPdb(cif);
      return 0;
    }
    if (mode == "boltz_templates") {
      auto s1 = lf::pdbSeqres("SEQRES   1 A    4  ALA GLY VAL LEU                                      1CRN  13\n", "A");
      auto s2 = lf::pdbSeqres("SEQRES   1 A    3  ala gly val\r\n", "A");
      if (s1.size() != 4 || s2.size() != 3 || s2[0] != "ALA") return 3;
      lf::BuildOptions o;
      o.text = "SEQRES   1 A    6  TRP TRP TRP ALA GLY VAL\n"
               "ATOM      1  N   ALA A   4       0.000   0.000   0.000  1.00 50.00           N\n"
               "ATOM      2  CA  ALA A   4       1.400   0.000   0.000  1.00 50.00           C\n"
               "ATOM      3  C   ALA A   4       2.500   1.000   0.000  1.00 50.00           C\nEND\n";
      std::string ch = "A"; o.chain = &ch; o.query = "WWW"; o.tokens = 3;
      o.policy.modified = 1; o.policy.altlocFirst = true; o.policy.boltzOffsets = true;
      auto b = lf::buildTemplate(o);
      return (b.dropped && b.residues == 0) ? 0 : 4;
    }
    if (mode == "boltz_pool") {
      std::string seq = "ACDEFGHIKL", del300(300, 'a');
      auto m0 = lf::boltzChainMsa("", ">q\n" + seq + "\n>h1\nA" + del300 + "CDEFGHIKL\n", 16384);
      auto b = lf::featuriseProtein(seq, {});
      lf::applyBoltzMsa(b, {m0}, /*if2=*/true);
      return ((int)b.deletionMatrix[1 * b.tokens + 1] == 255) ? 0 : 3;
    }
    if (mode == "relax_cif") {
      std::vector<ScoreAtom> atoms(4);
      const char* nm[4] = {"N", "CA", "C", "O"};
      const char* el[4] = {"N", "C", "C", "O"};
      std::vector<float> pos = {0.f,0.f,0.f, 1.458f,0.f,0.f, 2.009f,1.42f,0.f, 1.251f,2.39f,0.f}, bf(4, 90.f);
      for (int i = 0; i < 4; ++i) {
        atoms[i].slot = i; atoms[i].chain = "A"; atoms[i].res = atoms[i].comp = "ALA";
        atoms[i].name = nm[i]; atoms[i].element = el[i]; atoms[i].seq = 1; atoms[i].icode = ' '; atoms[i].molecule = 1;
      }
      writeCif(argv[2], pos, bf.data(), atoms);
      std::ifstream cf(argv[2]);
      std::string cif((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
      auto loaded = omm_relax::readPdb(cif);
      return (loaded.chains.size() == 1 && loaded.chains[0].size() == 1 && loaded.chains[0][0].atoms.size() == 4) ? 0 : 3;
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "caught: %s\n", e.what());
    return 1;
  }
  return 2;
}
"""


def _write_mock_rfd4p_bundle(
    root: Path, feats_seq: list[str], feats_cond: list[str],
    latent_z_dim: int = 32, xt_pair_dist_dim: int = 30,
) -> tuple[Path, Path]:
    wdir = root / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    idx_lines: list[str] = []
    blob = bytearray()

    def add(name: str, count: int) -> None:
        idx_lines.append(f"t {name} {len(blob) // 4} {count}\n")
        blob.extend(struct.pack("<f", 0.01) * count)

    for i, f in enumerate(feats_seq):
        pre = f"w/nn.init_repr_factory.feat_creators.{i}"
        if f == "token_type": add(f"{pre}.embedding.weight", 8 * 32)
        elif f == "secondary_structure": add(f"{pre}.ss_embedding.weight", 6 * 16)
        elif f == "atom_charge": add(f"{pre}.embedding.weight", 16 * 16)
        elif f == "atomic_element": add(f"{pre}.embedding.weight", 128 * 16)
    for i, f in enumerate(feats_cond):
        if f == "cath_code":
            pre = f"w/nn.cond_factory.feat_creators.{i}"
            for k, rows in (("C", 16), ("A", 64), ("T", 2048)):
                add(f"{pre}.embedding_{k}.weight", rows * 32)

    (wdir / "model.idx").write_text("".join(idx_lines))
    (wdir / "model.bin").write_bytes(bytes(blob))
    cfg_path = root / "config.json"
    cfg_path.write_text(json.dumps({"config": {
        "nn": {
            "feats_seq": feats_seq, "feats_cond_seq": feats_cond,
            "feats_pair_repr": [
                "xt_bb_ca_pair_dists", "bond_mask", "bond_order", "is_aromatic",
                "canonical_polymer_ordering", "token_bond_path_length",
                "index_group_pair", "molecule_idx_pair", "molecule_entity_pair", "na_ss_pair",
            ],
            "feats_pair_cond": ["time_emb_bb_ca", "time_emb_local_latents"],
            "seq_sep_dim": 64, "xt_pair_dist_dim": xt_pair_dist_dim,
            "xt_pair_dist_min": 0.1, "xt_pair_dist_max": 3.0,
        },
        "autoencoder_config": {"nn_ae": {
            "latent_z_dim": latent_z_dim,
            "decoder": {"nlayers": 12, "token_dim": 768, "dim_cond": 128, "nheads": 12, "n_residue_types": 147},
        }},
    }}))
    return wdir, cfg_path


class RedteamMatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cpp-r4-redteam-")
        cls._work = Path(cls._tmp.name)
        env_f, env_r = os.environ.get("REDTEAM_FEATURISE_BIN"), os.environ.get("REDTEAM_RFD4P_BIN")
        cls._featurise = Path(env_f) if env_f and Path(env_f).exists() else _compile(ROOT / "featurise" / "featurise.cpp", cls._work / "featurise_asan")
        cls._rfd4p = Path(env_r) if env_r and Path(env_r).exists() else _compile(ROOT / "rfd4p" / "featurise" / "featurise.cpp", cls._work / "rfd4p_featurise_asan")
        helper_src = cls._work / "helper.cpp"
        helper_src.write_text(HELPER_CPP)
        cls._helper = _compile(helper_src, cls._work / "helper_asan")

    @classmethod
    def tearDownClass(cls) -> None: cls._tmp.cleanup()

    def _run(self, cmd: list[str], executable: Path | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=1:halt_on_error=1",
               "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}
        res = subprocess.run(cmd, executable=str(executable) if executable else None,
                             capture_output=True, text=True, timeout=timeout, env=env, check=False)
        self.assertGreaterEqual(res.returncode, 0, f"signal {-res.returncode}: {res.stderr}")
        for needle in ("AddressSanitizer", "UndefinedBehaviorSanitizer", "runtime error:"):
            self.assertNotIn(needle, res.stderr)
        return res

    def _tool(self, name: str, *args: str) -> subprocess.CompletedProcess[str]:
        return self._run([name, *args], executable=self._featurise)

    def _write(self, rel: str, data: str | bytes) -> Path:
        p = self._work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data) if isinstance(data, bytes) else p.write_text(data)
        return p

    def test_af3_security_fco_dos_and_dialects(self) -> None:
        deep = self._write("deep.json", "[" * 400 + "]" * 400)
        self.assertNotEqual(self._tool("af3-featurise", str(self._work / "o_deep"), "--no-weights", "--family=af3", f"--job={deep}").returncode, 0)
        for tag, payload in {
            "fco_bond": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV"}}], "bondedAtomPairs": [[["A", 1e30, "CA"], ["A", 2, "CA"]]]},
            "fco_mod": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV", "modifications": [{"ptmType": "SEP", "ptmPosition": 1e30}]}}]},
            "fco_contact": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV"}}], "constraints": [{"contact": {"token1": ["A", 1e30], "token2": ["A", 2], "maxDistance": 6.0}}]},
            "dos_smiles": {"name": "x", "modelSeeds": [1], "sequences": [{"ligand": {"id": "A", "smiles": "C" * 4200}}]},
            "huge_dist": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV"}}], "constraints": [{"contact": {"token1": ["A", 1], "token2": ["A", 2], "maxDistance": 1e300}}]},
            "null_tpl_idx": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV", "templates": [{"mmcif": "data_x\n", "queryIndices": [None], "templateIndices": [0]}]}}]},
            "fco_resnum": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AG"}}], "modelResidueNumbering": {"A": [1, 1e30]}},
            "long_smiles_iso": {"name": "x", "modelSeeds": [1], "sequences": [{"ligand": {"id": "A", "smiles": "[" + "9" * 80000 + "C]"}}]},
        }.items():
            p = self._write(f"af3_{tag}.json", json.dumps(payload))
            self.assertNotEqual(self._tool("af3-featurise", str(self._work / f"out_{tag}"), "--no-weights", "--family=af3", f"--job={p}").returncode, 0, tag)
        for bad_flag in ("--max-msa=0", "--seed=abc", "--atomize=A:0", "--pocket=A:A:1:6"):
            self.assertNotEqual(self._tool("af3-featurise", str(self._work / "o_flag"), "--no-weights", "--family=af3", "--sequence=AGV", bad_flag).returncode, 0, bad_flag)

        marker = self._work / "pwned_marker"
        r = self._tool("af3-featurise", str(self._work / f"dir$(touch {marker})"), "--no-weights", "--family=af3", "--sequence=AGV")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(marker.exists())
        boltz_job = self._write("boltz_c.json", json.dumps({
            "name": "b", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV"}}, {"protein": {"id": "B", "sequence": "AGV"}}],
            "constraints": [{"pocket": {"binder": "B", "contacts": [["A", 1]], "maxDistance": 6.0}}],
        }))
        self.assertEqual(self._tool("af3-featurise", str(self._work / "o_boltz"), "--no-weights", "--family=boltz2", f"--job={boltz_job}").returncode, 0)
        self.assertEqual(self._tool("af3-featurise", str(self._work / "o_odde"), "--no-weights", "--family=opendde_v2", "--sequence=AXG").returncode, 0)

    def test_af2_ef2_bioemu2_and_prepare_input_entrypoints(self) -> None:
        w_af2 = self._work / "w_af2"
        w_af2.mkdir(exist_ok=True)
        (w_af2 / "model.idx").write_text("m meta/multimer 0\n")
        (w_af2 / "model.bin").write_bytes(b"")
        a3m = self._write("q.a3m", ">q\nACDEFGHIK\n")
        pdb = self._write("t.pdb", "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n"
                                   "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C\n"
                                   "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 90.00           C\n"
                                   "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 90.00           O\nEND\n")
        self.assertEqual(self._tool("af2-featurise", str(self._work / "o_af2"), f"--weights={w_af2}", f"--a3m={a3m}", f"--template={pdb}:A").returncode, 0)
        self.assertNotEqual(self._tool("af2-featurise", str(self._work / "o_af2_b"), f"--weights={w_af2}", "--sequence=AGV", "--max-msa=1e30").returncode, 0)

        ef2_job = self._write("ef2_gap.json", json.dumps({"name": "g", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV"}}], "modelResidueNumbering": {"A": [1, 2, 10]}}))
        self.assertEqual(self._tool("ef2-featurise", str(self._work / "o_ef2"), f"--job={ef2_job}").returncode, 0)
        self.assertNotEqual(self._tool("ef2-featurise", str(self._work / "o_ef2_b"), "--sequence=AGV", "--max-msa=1e30").returncode, 0)

        for tag, payload in {
            "short_contact": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AGV"}}], "constraints": [{"pocket": {"binder": "A", "contacts": [["A"]], "maxDistance": 6.0}}]},
            "bad_num_key": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AG"}}], "modelResidueNumbering": {"A": [1, 2], "UNKNOWN": [1]}},
            "neg_lig_res": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "AG"}}, {"ligand": {"id": "B", "smiles": "CC"}}], "bondedAtomPairs": [[["A", 1, "CA"], ["B", 0, "C1"]]]},
            "fco_dss_xl": {"name": "x", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": "KAK"}}], "crosslinks": [{"name": "DSS", "residue_pairs": [[["A", 1e30], ["A", 3]]]}]},
        }.items():
            p = self._write(f"be2_{tag}.json", json.dumps(payload))
            self.assertNotEqual(self._tool("bioemu2-featurise", str(self._work / f"o_be2_{tag}"), f"--job={p}").returncode, 0, tag)
        self.assertNotEqual(self._tool("bioemu2-featurise", str(self._work / "o_be2_f"), "--sequence=AGV", "--propagation-steps=1e30").returncode, 0)

        for tag, payload in {
            "copies": {"entities": [{"type": "protein", "sequence": "AGV", "copies": 99999}]},
            "tpl_fco": {"entities": [{"type": "protein", "sequence": "AGV", "templates": [{"mmcif": "data_x\n", "queryIndices": [1e30], "templateIndices": [0]}]}]},
        }.items():
            pi_job = self._write(f"pi_{tag}.json", json.dumps(payload))
            self.assertNotEqual(self._tool("prepare-input", f"--job={pi_job}", f"--out={self._work / f'pi_out_{tag}.json'}").returncode, 0, tag)

    def test_helpers_potentials_steer_helico_boltz_relax(self) -> None:
        for tag, yml in {
            "deep": "a:\n" + "".join(" " * (2 * i) + f"k{i}:\n" for i in range(1, 150)) + " " * 300 + "v: 1\n",
            "nan": "p:\n  potential_type: distance\n  guidance_interval: .nan\n",
            "zero_gi": "p:\n  potential_type: distance\n  guidance_interval: 0\n  guidance_weight: 1.0\n",
            "fco_gi": "p:\n  potential_type: distance\n  guidance_interval: 1e30\n  guidance_weight: 1.0\n",
        }.items():
            p = self._write(f"pot_{tag}.yaml", yml)
            self.assertNotEqual(self._run([str(self._helper), "yaml_reject", str(p)]).returncode, 0, tag)
        # Valid BondLengthPotential control passes; sigma_tolerance: 1e40 fails with float32 diagnostic.
        tol_tmpl = (
            "potentials:\n"
            "  - _target_: bioemu.potentials.BondLengthPotential\n"
            "    sigma_tolerance: {tol}\n"
            "    parameters:\n"
            "      guidance_interval: 1\n"
            "      guidance_weight: 0.05\n"
            "      resampling_weight: 0.1\n"
        )
        p_tol_ok = self._write("pot_tol_ok.yaml", tol_tmpl.format(tol="1"))
        r_tol_ok = self._run([str(self._helper), "yaml_reject", str(p_tol_ok)])
        self.assertEqual(r_tol_ok.returncode, 0, r_tol_ok.stderr)
        p_tol_bad = self._write("pot_tol_bad.yaml", tol_tmpl.format(tol="1e40"))
        r_tol_bad = self._run([str(self._helper), "yaml_reject", str(p_tol_bad)])
        self.assertNotEqual(r_tol_bad.returncode, 0)
        self.assertIn("sigma_tolerance must be a finite nonnegative float32", r_tol_bad.stderr)
        for mode in ("steer_nearpairs", "smiles_181", "helico_ws", "boltz_templates", "boltz_pool", "backbone_bonds", "ccd_charge", "long_regex_and_prop", "templates_cif_wrap", "relax_remark_and_wrap"):
            self.assertEqual(self._run([str(self._helper), mode]).returncode, 0, mode)
        for bad_mode in ("relax_nonfinite_pdb", "relax_nonfinite_cif"):
            self.assertNotEqual(self._run([str(self._helper), bad_mode]).returncode, 0, bad_mode)
        self.assertEqual(self._run([str(self._helper), "relax_cif", str(self._work / "r.cif")]).returncode, 0)

    def test_rfd4p_hardening_and_dynamic_config(self) -> None:
        bcif_col = _mp_map([("name", _mp_str("Cartn_x")), ("data", _mp_map([
            ("data", _mp_bin(struct.pack("<f", 1.0))),
            ("encoding", _mp_arr([
                _mp_map([("kind", _mp_str("IntervalQuantization")), ("min", _mp_f64(0.0)), ("max", _mp_f64(1.0)), ("numSteps", _mp_int(1))]),
                _mp_map([("kind", _mp_str("ByteArray")), ("type", _mp_int(32))]),
            ]))]))])
        bcif_bad = self._write("bad.bcif", _mp_map([("dataBlocks", _mp_arr([_mp_map([("categories", _mp_arr([_mp_map([("name", _mp_str("_atom_site")), ("columns", _mp_arr([bcif_col]))])]))])]))]))
        self.assertNotEqual(self._run([str(self._rfd4p), f"--dump-cif={bcif_bad}"]).returncode, 0)

        cif = self._write("mini.cif", (
            "data_m\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_formal_charge\n"
            "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 N N . ALA A 1 1 ? 0 0 0 1 20 0 1 A 1\nATOM 2 C CA . ALA A 1 1 ? 1.45 0 0 1 20 0 1 A 1\n"
            "ATOM 3 C C . ALA A 1 1 ? 2.0 1.4 0 1 20 0 1 A 1\nATOM 4 O O . ALA A 1 1 ? 1.2 2.4 0 1 20 0 1 A 1\n"))
        for bad_sel in ("(" * 200 + "res_id == 1" + ")" * 200, "a/" * 500 + "1", "sel('A/*/[1-999999999]/*')"):
            self.assertNotEqual(self._run([str(self._rfd4p), f"--dump-cif={cif}", f"--select={bad_sel}"]).returncode, 0)

        reordered_seq = [
            "chain_centroid_xyz", "chirality", "atomic_element", "atom_charge", "na_ss_state", "hotspot", "metal_coord",
            "hydrophobic", "saltbridge", "pication", "pistack", "hbond_modernized", "secondary_structure", "rasa_binned",
            "cond_a37coors_internal_nm", "cond_a37coors_nm", "sequence_probabilities", "token_type", "xt_local_latents",
            "xt_bb_ca", "coord_group_seq",
        ]
        reordered_cond = ["recycle_remaining", "cath_code", "time_emb_bb_ca", "time_emb_local_latents"]
        wdir, cfg = _write_mock_rfd4p_bundle(self._work / "rfd4p_dyn", reordered_seq, reordered_cond, latent_z_dim=16)
        out_dyn = self._work / "rfd4p_dyn_out"
        r = self._run([str(self._rfd4p), str(out_dyn), f"--weights={wdir}", f"--config={cfg}", "--length=4", "--seed=7", "--generate"])
        self.assertEqual(r.returncode, 0, r.stderr)
        meta = dict(line.split()[1:3] for line in (out_dyn / "model.idx").read_text().splitlines() if line.startswith("m "))
        self.assertEqual(int(float(meta["meta/seqFeatDim"])), 897 - 16)
        self.assertEqual(int(float(meta["meta/decFeatDim"])), 214 - 16)
        self.assertEqual(int(float(meta["meta/recycleDim"])), 1)
        self.assertEqual(int(float(meta["meta/recycleCondOff"])), 0)
        idx_dyn = (out_dyn / "model.idx").read_text()
        gen_dyn = (self._work / "rfd4p_dyn_out-gen" / "model.idx").read_text()
        for key in ("in/condRem0", "in/condLast"):
            self.assertIn(f"t {key} ", idx_dyn)
        for key in ("g/condRem0", "g/condLast"):
            self.assertIn(f"t {key} ", gen_dyn)
        # Re-running with an invalid decoder config or recycle_schedule must fail BEFORE truncating existing outputs.
        prev_bin = (out_dyn / "model.bin").read_bytes()
        prev_gen_bin = (self._work / "rfd4p_dyn_out-gen" / "model.bin").read_bytes()
        self.assertGreater(len(prev_bin), 0)
        self.assertGreater(len(prev_gen_bin), 0)
        c_bad_heads = json.loads(cfg.read_text())
        c_bad_heads["config"]["autoencoder_config"]["nn_ae"]["decoder"]["nheads"] = 0
        p_bad_heads = self._work / "rfd4p_bad_heads.json"
        p_bad_heads.write_text(json.dumps(c_bad_heads))
        r_bad_heads = self._run([str(self._rfd4p), str(out_dyn), f"--weights={wdir}", f"--config={p_bad_heads}", "--length=4", "--seed=7", "--generate"])
        self.assertNotEqual(r_bad_heads.returncode, 0)
        self.assertEqual((out_dyn / "model.bin").read_bytes(), prev_bin)
        self.assertEqual((self._work / "rfd4p_dyn_out-gen" / "model.bin").read_bytes(), prev_gen_bin)
        r_bad_rec = self._run([str(self._rfd4p), str(out_dyn), f"--weights={wdir}", f"--config={cfg}", "--length=4", "--seed=7", "--recycle=typo", "--generate"])
        self.assertNotEqual(r_bad_rec.returncode, 0)
        self.assertEqual((out_dyn / "model.bin").read_bytes(), prev_bin)
        self.assertEqual((self._work / "rfd4p_dyn_out-gen" / "model.bin").read_bytes(), prev_gen_bin)
        # Same invalid recycle_schedule WITHOUT --generate (via spec JSON) must also fail and preserve model.bin.
        bad_rec_spec = self._write("bad_rec_spec.json", json.dumps({"contig": "a1:4-4P", "recycle_schedule": "typo"}))
        r_bad_rec_nogen = self._run([str(self._rfd4p), str(out_dyn), f"--weights={wdir}", f"--config={cfg}", f"--spec={bad_rec_spec}", "--seed=7"])
        self.assertNotEqual(r_bad_rec_nogen.returncode, 0)
        self.assertEqual((out_dyn / "model.bin").read_bytes(), prev_bin)
        # Non-partial --generate must also validate a present encoder object before opening any output Dir.
        for tag, enc_obj in (
            ("nonpartial_enc_nheads0", {"nlayers": 2, "token_dim": 64, "dim_cond": 32, "nheads": 0, "feats_seq": ["token_type"]}),
            ("nonpartial_enc_feats_str", {"nlayers": 2, "token_dim": 64, "dim_cond": 32, "nheads": 2, "feats_seq": "token_type"}),
        ):
            c_np = json.loads(cfg.read_text())
            c_np["config"]["autoencoder_config"]["nn_ae"]["encoder"] = enc_obj
            p_np = self._work / f"rfd4p_{tag}.json"
            p_np.write_text(json.dumps(c_np))
            r_np = self._run([str(self._rfd4p), str(out_dyn), f"--weights={wdir}", f"--config={p_np}", "--length=4", "--seed=7", "--generate"])
            self.assertNotEqual(r_np.returncode, 0, tag)
            self.assertEqual((out_dyn / "model.bin").read_bytes(), prev_bin, tag)
            self.assertEqual((self._work / "rfd4p_dyn_out-gen" / "model.bin").read_bytes(), prev_gen_bin, tag)

        # RFD4-P N7: dynamic t_emb_dim, multi-bucket recycle.conditioning_dim, noise_align_chirality*, decoder feats_seq.
        cfg_n7 = json.loads(cfg.read_text())
        cfg_n7["config"]["nn"]["t_emb_dim"] = 128
        cfg_n7["config"]["nn"]["noise_align_chirality"] = False
        cfg_n7["config"]["nn"]["noise_align_chirality_translate"] = True
        cfg_n7["config"]["nn"]["recycle"] = {"grad": "last2", "conditioning_dim": 3}
        cfg_n7["config"]["autoencoder_config"]["nn_ae"]["decoder"].update({
            "feats_seq": ["ca_coors_nm", "z_latent_seq", "token_type", "cond_residue_type"],
            "token_type_emb_dim": 16,
            "cond_residue_type_emb_dim": 64,
        })
        cfg_n7_path = self._work / "rfd4p_n7_cfg.json"
        cfg_n7_path.write_text(json.dumps(cfg_n7))
        out_n7 = self._work / "rfd4p_n7_out"
        r_n7 = self._run([str(self._rfd4p), str(out_n7), f"--weights={wdir}", f"--config={cfg_n7_path}", "--length=4", "--seed=7", "--generate"])
        self.assertEqual(r_n7.returncode, 0, r_n7.stderr)
        idx_n7 = (out_n7 / "model.idx").read_text()
        gen_n7 = (self._work / "rfd4p_n7_out-gen" / "model.idx").read_text()
        meta_n7 = dict(line.split()[1:3] for line in idx_n7.splitlines() if line.startswith("m "))
        gmeta_n7 = dict(line.split()[1:3] for line in gen_n7.splitlines() if line.startswith("m "))
        self.assertEqual(int(float(meta_n7["meta/recycleDim"])), 3)
        self.assertEqual(int(float(meta_n7["meta/recycleCondOff"])), 0)
        self.assertEqual(int(float(meta_n7["meta/decFeatDim"])), 3 + 16 + 16 + 64)
        self.assertEqual(int(float(meta_n7["meta/condFeatDim"])), 3 + 96 + 128 + 128)
        self.assertEqual(int(float(gmeta_n7["meta/recycleDim"])), 3)
        self.assertEqual(int(float(gmeta_n7["meta/alignChirality"])), 0)
        self.assertEqual(int(float(gmeta_n7["meta/alignChiralityTranslate"])), 0)
        for key in ("in/condRem0", "in/condRem1", "in/condRem2", "in/condLast"):
            self.assertIn(f"t {key} ", idx_n7)
        for key in ("g/condRem0", "g/condRem1", "g/condRem2", "g/condLast"):
            self.assertIn(f"t {key} ", gen_n7)
        # Verify one-hot recycle_remaining encoding in model.bin for buckets 0, 1, 2 (001 for k=2).
        t_idx = {p[1]: (int(p[2]), int(p[3])) for line in idx_n7.splitlines() if line.startswith("t ") for p in [line.split()]}
        bin_n7 = (out_n7 / "model.bin").read_bytes()
        for k, expect in ((0, (1.0, 0.0, 0.0)), (1, (0.0, 1.0, 0.0)), (2, (0.0, 0.0, 1.0))):
            off, _ = t_idx[f"in/condRem{k}"]
            vals = struct.unpack_from("<3f", bin_n7, off * 4)
            self.assertEqual(vals, expect, f"condRem{k}")
        off_last, _ = t_idx["in/condLast"]
        self.assertEqual(struct.unpack_from("<3f", bin_n7, off_last * 4), (1.0, 0.0, 0.0))

        # When recycle_remaining is absent from feats_cond_seq, omit redundant condRem*/condLast tensors.
        no_rec_cond = ["cath_code", "time_emb_bb_ca", "time_emb_local_latents"]
        wdir_nr, cfg_nr_base = _write_mock_rfd4p_bundle(self._work / "rfd4p_norec", reordered_seq, no_rec_cond, latent_z_dim=16)
        cfg_nr = json.loads(cfg_nr_base.read_text())
        cfg_nr["config"]["nn"]["recycle"] = {"grad": "last2", "conditioning_dim": 3}
        cfg_nr_path = self._work / "rfd4p_norec_cfg.json"
        cfg_nr_path.write_text(json.dumps(cfg_nr))
        out_nr = self._work / "rfd4p_norec_out"
        r_nr = self._run([str(self._rfd4p), str(out_nr), f"--weights={wdir_nr}", f"--config={cfg_nr_path}", "--length=4", "--seed=7", "--generate"])
        self.assertEqual(r_nr.returncode, 0, r_nr.stderr)
        idx_nr = (out_nr / "model.idx").read_text()
        gen_nr = (self._work / "rfd4p_norec_out-gen" / "model.idx").read_text()
        for bad_t in ("t in/condLast ", "t in/condRem0 ", "m meta/recycleCondOff "):
            self.assertNotIn(bad_t, idx_nr)
        for bad_t in ("t g/condLast ", "t g/condRem0 ", "m meta/recycleCondOff "):
            self.assertNotIn(bad_t, gen_nr)

        # Reject invalid decoder integer dims and unknown decoder.feats_seq entries.
        for bad_tag, patch in (
            ("neg_tt", {"token_type_emb_dim": -1}),
            ("frac_tt", {"token_type_emb_dim": 1.5}),
            ("bogus_feat", {"feats_seq": ["ca_coors_nm", "bogus"]}),
        ):
            c_bad = json.loads(cfg_n7_path.read_text())
            c_bad["config"]["autoencoder_config"]["nn_ae"]["decoder"].update(patch)
            p_bad = self._work / f"rfd4p_bad_{bad_tag}.json"
            p_bad.write_text(json.dumps(c_bad))
            res_bad = self._run([str(self._rfd4p), str(self._work / f"rfd4p_bad_{bad_tag}_out"),
                                 f"--weights={wdir}", f"--config={p_bad}", "--length=4", "--seed=7"])
            self.assertNotEqual(res_bad.returncode, 0, bad_tag)

        # Verify noise_align_chirality_translate shifts rotated chirality vectors by each frame's noisy origin.
        chiral_cif = self._write("chiral_lig.cif", (
            "data_ch\n"
            "loop_\n_entity.id\n_entity.type\n1 non-polymer\n"
            "loop_\n_chem_comp.id\n_chem_comp.type\nQ99 non-polymer\n"
            "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
            "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_aromatic_flag\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
            "Q99 C1 C 0 N N\nQ99 N1 N 0 N N\nQ99 O1 O 0 N N\nQ99 S1 S 0 N N\nQ99 F1 F 0 N N\n"
            "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
            "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n"
            "Q99 C1 N1 SING N\nQ99 C1 O1 SING N\nQ99 C1 S1 SING N\nQ99 C1 F1 SING N\n"
            "loop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_formal_charge\n"
            "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
            "HETATM 1 C C1 . Q99 L 1 . ? 0.0 0.0 0.0 1 20 0 1 L 1\n"
            "HETATM 2 N N1 . Q99 L 1 . ? 1.0 1.0 1.0 1 20 0 1 L 1\n"
            "HETATM 3 O O1 . Q99 L 1 . ? -1.0 -1.0 1.0 1 20 0 1 L 1\n"
            "HETATM 4 S S1 . Q99 L 1 . ? 1.0 -1.0 -1.0 1 20 0 1 L 1\n"
            "HETATM 5 F F1 . Q99 L 1 . ? -1.0 1.0 -1.0 1 20 0 1 L 1\n"
        ))
        chiral_spec = self._write("chiral_spec.json", json.dumps({"input": str(chiral_cif), "specMode": False}))
        chir_runs = {}
        for trans_flag in (False, True):
            c_ch = json.loads(cfg.read_text())
            c_ch["config"]["nn"]["noise_align_chirality"] = True
            c_ch["config"]["nn"]["noise_align_chirality_translate"] = trans_flag
            p_ch = self._work / f"rfd4p_chir_{int(trans_flag)}.json"
            p_ch.write_text(json.dumps(c_ch))
            o_ch = self._work / f"rfd4p_chir_{int(trans_flag)}_out"
            r_ch = self._run([str(self._rfd4p), str(o_ch), f"--weights={wdir}", f"--config={p_ch}",
                              f"--spec={chiral_spec}", "--seed=7", "--generate"])
            self.assertEqual(r_ch.returncode, 0, r_ch.stderr)
            gm = dict(line.split()[1:3] for line in (self._work / f"rfd4p_chir_{int(trans_flag)}_out-gen" / "model.idx").read_text().splitlines() if line.startswith("m "))
            self.assertEqual(int(float(gm["meta/alignChirality"])), 1)
            self.assertEqual(int(float(gm["meta/alignChiralityTranslate"])), 1 if trans_flag else 0)
            chir_off = int(float(gm["meta/chirOff"]))
            idx_c = (o_ch / "model.idx").read_text()
            mc = dict(line.split()[1:3] for line in idx_c.splitlines() if line.startswith("m "))
            tc = {p[1]: (int(p[2]), int(p[3])) for line in idx_c.splitlines() if line.startswith("t ") for p in [line.split()]}
            bc = (o_ch / "model.bin").read_bytes()
            seq_off, seq_len = tc["in/seq"]
            ca_off, ca_len = tc["in/caNm"]
            seq_dim = int(float(mc["meta/seqFeatDim"]))
            chir_runs[trans_flag] = (
                struct.unpack_from(f"<{seq_len}f", bc, seq_off * 4),
                struct.unpack_from(f"<{ca_len}f", bc, ca_off * 4),
                seq_dim,
                chir_off,
            )
        seq0, ca0, sdim, coff = chir_runs[False]
        seq1, ca1, _, _ = chir_runs[True]
        self.assertEqual(ca0, ca1)
        # Neighbor token 1 (N1) has its chirality slots owned by center token 0 (C1); translating adds ca0[0:3].
        origin = ca0[0:3]
        self.assertTrue(any(abs(x) > 1e-3 for x in origin))
        for j in range(3):
            diff = seq1[1 * sdim + coff + j] - seq0[1 * sdim + coff + j]
            self.assertAlmostEqual(diff, origin[j], places=4)

        # Encoder element_emb_dim -> meta/elDim and non-overlapping feature offsets.
        c_el = json.loads(cfg.read_text())
        c_el["config"]["autoencoder_config"]["nn_ae"]["encoder"] = {
            "nlayers": 2, "token_dim": 64, "dim_cond": 32, "nheads": 2,
            "token_type_emb_dim": 16, "element_emb_dim": 10, "charge_emb_dim": 12,
            "feats_seq": ["atom37_element_charge_embedding", "token_type"],
        }
        p_el = self._work / "rfd4p_el_cfg.json"
        p_el.write_text(json.dumps(c_el))
        el_spec = self._write("el_spec.json", json.dumps({
            "input": str(chiral_cif), "specMode": False, "partial_trajectory_fraction_steps": 0.5,
        }))
        o_el = self._work / "rfd4p_el_out"
        r_el = self._run([str(self._rfd4p), str(o_el), f"--weights={wdir}", f"--config={p_el}",
                          f"--spec={el_spec}", "--seed=7", "--generate"])
        self.assertEqual(r_el.returncode, 0, r_el.stderr)
        em = dict(line.split()[1:3] for line in (self._work / "rfd4p_el_out-enc" / "model.idx").read_text().splitlines() if line.startswith("m "))
        self.assertEqual(int(float(em["meta/elDim"])), 10)
        self.assertEqual(int(float(em["meta/encOffElCh"])), 0)
        self.assertEqual(int(float(em["meta/encFeatDim"])), 37 * (10 + 12) + 16)
        # Invalid encoder.nheads (0) and non-array encoder.feats_seq ("token_type") must fail BEFORE truncating outputs.
        prev_el_bin = (o_el / "model.bin").read_bytes()
        prev_el_gen = (self._work / "rfd4p_el_out-gen" / "model.bin").read_bytes()
        prev_el_enc = (self._work / "rfd4p_el_out-enc" / "model.bin").read_bytes()
        self.assertGreater(len(prev_el_bin), 0)
        self.assertGreater(len(prev_el_gen), 0)
        self.assertGreater(len(prev_el_enc), 0)
        for tag, mut in (
            ("enc_nheads0", lambda e: e.__setitem__("nheads", 0)),
            ("enc_feats_str", lambda e: e.__setitem__("feats_seq", "token_type")),
        ):
            c_bad_enc = json.loads(p_el.read_text())
            mut(c_bad_enc["config"]["autoencoder_config"]["nn_ae"]["encoder"])
            p_bad_enc = self._work / f"rfd4p_{tag}.json"
            p_bad_enc.write_text(json.dumps(c_bad_enc))
            r_bad_enc = self._run([str(self._rfd4p), str(o_el), f"--weights={wdir}", f"--config={p_bad_enc}",
                                   f"--spec={el_spec}", "--seed=7", "--generate"])
            self.assertNotEqual(r_bad_enc.returncode, 0, tag)
            self.assertEqual((o_el / "model.bin").read_bytes(), prev_el_bin, tag)
            self.assertEqual((self._work / "rfd4p_el_out-gen" / "model.bin").read_bytes(), prev_el_gen, tag)
            self.assertEqual((self._work / "rfd4p_el_out-enc" / "model.bin").read_bytes(), prev_el_enc, tag)

        # rfd4p::postprocess bounds check when nTokenTypes exceeds allowed.size()/nTypes (e.g. 8 vs 7*147=1029).
        pp_dir = self._work / "pp_check"
        (pp_dir / "rfd4p" / "src").mkdir(parents=True)
        (pp_dir / "sub" / "rfd4p" / "src").mkdir(parents=True)
        (pp_dir / "sub" / "rfd4p" / "featurise").mkdir(parents=True)
        (pp_dir / "rfd4p" / "src" / "decoder.cuh").write_text("#pragma once\n")
        (pp_dir / "rfd4p" / "src" / "sampler.cuh").write_text("#pragma once\n")
        for fname in ("generate.cuh", "superpose.h", "assign.h"):
            (pp_dir / "sub" / "rfd4p" / "src" / fname).symlink_to(ROOT / "rfd4p" / "src" / fname)
        (pp_dir / "sub" / "rfd4p" / "featurise" / "tables.inc").symlink_to(ROOT / "rfd4p" / "featurise" / "tables.inc")
        pp_src = pp_dir / "postprocess_oob_test.cpp"
        pp_src.write_text(
            '#include <cassert>\n#include <cmath>\n#include <vector>\n#include "jsmath.h"\n'
            'struct Dim3 { int x; };\nstatic const Dim3 blockIdx{0}, threadIdx{0}, blockDim{1};\n'
            '#define __global__ inline\n#define __device__ inline\n#define __restrict__\n'
            '#include "sub/rfd4p/src/generate.cuh"\n'
            'int main() {\n'
            '  const int n = 2, nTypes = 147;\n'
            '  std::vector<float> logits(n * nTypes, -1.0f), coorsFlat(n * 111, 0.25f), presence(n * 37, 1.0f);\n'
            '  logits[5] = 3.0f; logits[nTypes + 9] = 4.0f;\n'
            '  std::vector<float> caNm = {1, 2, 3, 4, 5, 6}, emit = {1, 1}, pad = {1, 1};\n'
            '  std::vector<int> seq = {0, 0}, tokenType = {7, 99}, coordGroup(n * 37, -1);\n'
            '  std::vector<int> allowed(7 * nTypes, 1), legal(nTypes * 37, 1);\n'
            '  auto rel = rfd4p::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq, tokenType,\n'
            '                                coordGroup, allowed, legal, emit, pad, false, 8);\n'
            '  if (rel.residueType[0] != 5 || rel.residueType[1] != 9) return 1;\n'
            '  if (std::fabs(rel.coors[0] - 12.5f) > 1e-4f) return 2;\n'
            '  auto absOut = rfd4p::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq, tokenType,\n'
            '                                   coordGroup, allowed, legal, emit, pad, true, 8);\n'
            '  if (std::fabs(absOut.coors[0] - 2.5f) > 1e-4f) return 3;\n'
            '  std::vector<int> emptyAllowed;\n'
            '  auto emp = rfd4p::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq, tokenType,\n'
            '                                coordGroup, emptyAllowed, legal, emit, pad, false, 8);\n'
            '  if (emp.residueType[0] != 0) return 4;\n'
            '  // Built-in 7x147 allowed table with nTypes=146 must still stride by 147 (RNA selects res 22, not DNA res 27).\n'
            '  const int nT146 = 146;\n'
            '  std::vector<int> stdAllowed(rfd4p::tables::ALLOWED_RESIDUE_TYPES.begin(),\n'
            '                              rfd4p::tables::ALLOWED_RESIDUE_TYPES.end());\n'
            '  std::vector<float> l146(nT146, -1.0f), cf1(111, 0.0f), pr1(37, 1.0f), ca1 = {0, 0, 0}, em1 = {1}, pd1 = {1};\n'
            '  l146[22] = 5.0f; l146[27] = 9.0f;\n'
            '  std::vector<int> sq1 = {0}, tt1 = {1}, cg1(37, -1);\n'
            '  auto out146 = rfd4p::postprocess(1, nT146, l146, cf1, pr1, ca1, sq1, tt1,\n'
            '                                   cg1, stdAllowed, legal, em1, pd1, false, 7);\n'
            '  if (out146.residueType[0] != 22) return 5;\n'
            '  // Custom 21x49 allowed table (also 1029 entries!) with nTokenTypes=21 must stride by 49, not 147.\n'
            '  const int nT49 = 49;\n'
            '  std::vector<int> custom21x49(21 * nT49, 0);\n'
            '  custom21x49[1 * nT49 + 22] = 1;\n'
            '  custom21x49[1 * 147 + 27] = 1; // would win if mistakenly strided by 147\n'
            '  std::vector<float> l49(nT49, -1.0f);\n'
            '  l49[22] = 5.0f; l49[27] = 9.0f;\n'
            '  auto out21x49 = rfd4p::postprocess(1, nT49, l49, cf1, pr1, ca1, sq1, tt1,\n'
            '                                     cg1, custom21x49, legal, em1, pd1, false, 21);\n'
            '  return out21x49.residueType[0] == 22 ? 0 : 6;\n'
            '}\n'
        )
        pp_bin = pp_dir / "postprocess_oob_test"
        res_pp_c = self._run([
            "g++", "-std=c++20", "-O1", "-g1", "-pipe",
            "-fsanitize=address,undefined,float-cast-overflow", "-fno-omit-frame-pointer",
            f"-I{pp_dir}", f"-I{ROOT / 'featurise'}", str(pp_src), "-o", str(pp_bin),
        ], timeout=180)
        self.assertEqual(res_pp_c.returncode, 0, res_pp_c.stderr)
        res_pp_r = self._run([str(pp_bin)])
        self.assertEqual(res_pp_r.returncode, 0, res_pp_r.stderr)

        for bad_args in (["--length=-5"], ["--length=9999999"], ["--length=4", "--step=999"]):
            self.assertNotEqual(self._run([str(self._rfd4p), str(self._work / "rfd4p_bcli"), f"--weights={wdir}", f"--config={cfg}", *bad_args]).returncode, 0)
        for name, txt in {
            "unclosed.yaml": "contig: {a: 1\n",
            "tail.json": json.dumps({"contig": "a1:4-4P", "sampling": {"bb_ca": {"schedule": {"tail_steps": 0, "tail_step_multiplier": 1e30}}}}),
            "contig.json": json.dumps({"contig": "a1:2147483647-2147483647P"}),
        }.items():
            sp = self._write(f"bad_{name}", txt)
            self.assertNotEqual(self._run([str(self._rfd4p), str(self._work / f"rfd4p_{name}"), f"--weights={wdir}", f"--config={cfg}", f"--spec={sp}"]).returncode, 0, name)
        _, bad_cfg = _write_mock_rfd4p_bundle(self._work / "rfd4p_badcfg", reordered_seq, reordered_cond, xt_pair_dist_dim=2)
        self.assertNotEqual(self._run([str(self._rfd4p), str(self._work / "rfd4p_badcfg_out"), f"--weights={wdir}", f"--config={bad_cfg}", "--length=4"]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
