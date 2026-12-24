// CPU-only: c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_parity_test.cpp -ldl -o /tmp/esmfold2_parity_test && /tmp/esmfold2_parity_test
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
using namespace lf;

// a temporary file under $TMPDIR (else /tmp), made by mkstemp
static std::string tempFile(const std::string& stem) {
  const char* dir = std::getenv("TMPDIR");
  std::string tmpl = std::string(dir && *dir ? dir : "/tmp") + "/" + stem + "-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back(0);
  int fd = mkstemp(buf.data()); assert(fd >= 0); close(fd);
  return std::string(buf.data());
}

static std::vector<int> readInts(const Esmfold2Export& ex, const std::string& name) {
  for (const auto& e : ex.entries.list) {
    if (e.name == name) {
      std::vector<int> out(e.size());
      std::memcpy(out.data(), e.data(), out.size() * sizeof(int));
      return out;
    }
  }
  assert(false && "missing int entry");
  return {};
}

static std::vector<float> readFloats(const Esmfold2Export& ex, const std::string& name) {
  for (const auto& e : ex.entries.list) {
    if (e.name == name) {
      std::vector<float> out(e.size());
      std::memcpy(out.data(), e.data(), out.size() * sizeof(float));
      return out;
    }
  }
  assert(false && "missing float entry");
  return {};
}

int main() {
  // 1. Unknown protein residue 'X' (UNK) via --sequence:
  //    - Stock esm351 prepare_esmfold2_input maps UNK -> input_id=24 ('X' in ESMC vocab;
  //      PROTEIN_3TO1 omits UNK, so _compute_esm_input_id returns DNA_RNA_LIGAND_INPUT_ID=24,
  //      matching EsmSequenceTokenizer().encode('ACXDE') == [0, 5, 23, 24, 13, 9, 2] and JAX).
  //    - Stock esm351 & JAX use biohub/ESMFold2/ccd.pkl's UNK conformer for ref_pos.
  {
    const auto out = exportEsmfold2(Args({"unused-output", "--sequence=ACXDE"}));
    const auto resType = readInts(out, "res_type");
    const auto inputIds = readInts(out, "input_ids");
    const auto lmIds = readInts(out, "lm/ids");
    const auto atomToToken = readInts(out, "atom_to_token");
    const auto atomMask = readFloats(out, "atom_mask");
    const auto refPos = readFloats(out, "ref_pos");

    assert((resType == std::vector<int>{2, 6, 22, 5, 8}));
    const std::vector<int> expectedInputIds = {5, 23, 24, 13, 9};
    if (inputIds != expectedInputIds) {
      std::cerr << "FAIL input_ids for ACXDE: got [" << inputIds[0] << "," << inputIds[1]
                << "," << inputIds[2] << "," << inputIds[3] << "," << inputIds[4]
                << "], expected [5,23,24,13,9]\n";
      return 1;
    }
    const std::vector<int> expectedLmIds = {0, 5, 23, 24, 13, 9, 2};
    if (lmIds != expectedLmIds) {
      std::cerr << "FAIL lm/ids for ACXDE: token 2 got " << lmIds[3] << ", expected 24\n";
      return 1;
    }

    // Check UNK (token 2) backbone atoms match biohub/ESMFold2/ccd.pkl UNK conformer:
    // N=(0.201591, 1.506756, 0.642573), CA=(0.350335, 0.079629, 0.344775),
    // C=(1.683884, -0.193825, -0.299616), O=(1.981595, 0.340949, -1.401979)
    const float expectedUnk[4][3] = {
      {0.201591f, 1.506756f, 0.642573f},
      {0.350335f, 0.079629f, 0.344775f},
      {1.683884f, -0.193825f, -0.299616f},
      {1.981595f, 0.340949f, -1.401979f},
    };
    int unkAtoms = 0;
    for (size_t a = 0; a < atomMask.size(); ++a) {
      if (atomMask[a] == 0.f || atomToToken[a] != 2) continue;
      assert(unkAtoms < 4);
      for (int k = 0; k < 3; ++k) {
        float diff = std::fabs(refPos[a * 3 + k] - expectedUnk[unkAtoms][k]);
        if (diff > 1e-4f) {
          std::cerr << "FAIL UNK ref_pos atom " << unkAtoms << " coord " << k
                    << ": got " << refPos[a * 3 + k] << ", expected " << expectedUnk[unkAtoms][k] << "\n";
          return 1;
        }
      }
      ++unkAtoms;
    }
    assert(unkAtoms == 4);
  }

  // 2. Unknown protein residue 'X' via AF3 JSON --job (GWSTXLEK).
  {
    const std::string path = tempFile("esmfold2-unk");
    std::ofstream(path) << R"({"name":"unk","dialect":"alphafold3","version":3,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"GWSTXLEK"}}]})";
    const auto out = exportEsmfold2(Args({"unused-output", "--job=" + path}));
    std::remove(path.c_str());

    const auto resType = readInts(out, "res_type");
    const auto inputIds = readInts(out, "input_ids");
    const auto lmIds = readInts(out, "lm/ids");
    assert(resType.size() == 8 && inputIds.size() == 8 && lmIds.size() == 10);
    const std::vector<int> wantIds = {6, 22, 8, 11, 24, 4, 9, 15};
    if (resType[4] != 22 || inputIds != wantIds || lmIds[5] != 24) {
      std::cerr << "FAIL job GWSTXLEK: res_type[4]=" << resType[4]
                << " input_ids[4]=" << inputIds[4]
                << " lm/ids[5]=" << lmIds[5] << " (expected 22, 24, 24)\n";
      return 1;
    }
  }

  // 3. Unknown RNA/DNA nucleotides ('N') must have all-zero ref_pos.
  for (const auto& [seq, kind] : std::vector<std::pair<std::string, std::string>>{
           {"ACNG", "rna"}, {"ACNT", "dna"}}) {
    const auto out = exportEsmfold2(Args({"unused-output", "--sequence=" + seq, "--kinds=" + kind}));
    const auto atomToToken = readInts(out, "atom_to_token");
    const auto atomMask = readFloats(out, "atom_mask");
    const auto refPos = readFloats(out, "ref_pos");
    int count = 0;
    for (size_t a = 0; a < atomMask.size(); ++a) {
      if (atomMask[a] == 0.f || atomToToken[a] != 2) continue;
      ++count;
      for (int k = 0; k < 3; ++k) {
        if (refPos[a * 3 + k] != 0.f) {
          std::cerr << "FAIL unknown " << kind << " ref_pos non-zero: " << refPos[a * 3 + k] << "\n";
          return 1;
        }
      }
    }
    assert(count > 0);
  }

  auto runJob = [&](const std::string& jsonText, const std::vector<std::string>& extra = {}) {
    const std::string path = tempFile("esmfold2-reg");
    std::ofstream(path) << jsonText;
    std::vector<std::string> a = {"unused-output", "--job=" + path};
    a.insert(a.end(), extra.begin(), extra.end());
    try {
      auto out = exportEsmfold2(Args(a));
      std::remove(path.c_str());
      return out;
    } catch (...) {
      std::remove(path.c_str());
      throw;
    }
  };
  auto expectReject = [&](const std::string& label, const std::string& jsonText) {
    bool threw = false;
    try { runJob(jsonText); } catch (const std::exception&) { threw = true; }
    if (!threw) { std::cerr << "FAIL expected refusal for: " << label << "\n"; std::exit(1); }
  };
  auto atomNameOf = [](const std::vector<int>& chars, int atom) {
    std::string s;
    for (int i = 0; i < 4; ++i) if (chars[atom * 4 + i] > 0) s.push_back((char)(chars[atom * 4 + i] + 32));
    return s;
  };

  // 4. Whole copies (A:DE:DE:DE) across sequence, ID array, separate entries, and differing MSA.
  {
    const std::vector<int> wantAsym{0, 1, 1, 2, 2, 3, 3};
    const std::vector<int> wantEnt{0, 1, 1, 1, 1, 1, 1};
    const std::vector<int> wantSym{0, 0, 0, 1, 1, 2, 2};
    const auto seqOut = exportEsmfold2(Args({"unused-output", "--sequence=A:DE:DE:DE"}));
    assert(readInts(seqOut, "asym_id") == wantAsym);
    assert(readInts(seqOut, "entity_id") == wantEnt);
    assert(readInts(seqOut, "sym_id") == wantSym);
    const std::vector<std::string> jobCases = {
      R"({"name":"c","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[{"protein":{"id":"H","sequence":"A"}},{"protein":{"id":["Z","B","T"],"sequence":"DE"}}]})",
      R"({"name":"c","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[{"protein":{"id":"H","sequence":"A"}},{"protein":{"id":"Z","sequence":"DE","unpairedMsa":">q\nDE\n>h\nDD\n"}},{"protein":{"id":"B","sequence":"DE"}},{"protein":{"id":"T","sequence":"DE"}}]})",
    };
    for (const auto& j : jobCases) {
      const auto out = runJob(j);
      assert(readInts(out, "asym_id") == wantAsym);
      assert(readInts(out, "entity_id") == wantEnt);
      assert(readInts(out, "sym_id") == wantSym);
    }
  }

  // 5. Unequal crops of one full sequence (A:CE:D:CD of A:CDE:CDE:CDE), with and without explicit entityByChain.
  for (const std::string& ebc : {std::string(), std::string(R"(,"entityByChain":{"H":"alpha","Z":"beta","B":"beta","T":"beta"})")}) {
    const std::string j =
        R"({"name":"crop","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"H","sequence":"A"}},)"
        R"({"protein":{"id":"Z","sequence":"CE","proteinContext":{"residues":["CYS","ASP","GLU"],"indices":[0,2]}}},)"
        R"({"protein":{"id":"B","sequence":"D","proteinContext":{"residues":["CYS","ASP","GLU"],"indices":[1]}}},)"
        R"({"protein":{"id":"T","sequence":"CD","proteinContext":{"residues":["CYS","ASP","GLU"],"indices":[0,1]}}})"
        R"(])" + ebc + "}";
    const auto out = runJob(j);
    assert((readInts(out, "asym_id") == std::vector<int>{0, 1, 1, 2, 3, 3}));
    assert((readInts(out, "entity_id") == std::vector<int>{0, 1, 1, 1, 1, 1}));
    assert((readInts(out, "sym_id") == std::vector<int>{0, 0, 0, 1, 2, 2}));
    assert((readInts(out, "residue_index") == std::vector<int>{0, 0, 2, 1, 0, 1}));
    assert((readInts(out, "token_index") == std::vector<int>{0, 1, 2, 3, 4, 5}));
    assert(readInts(out, "lm/ids").size() == 18);
    assert((readInts(out, "lm/token_to_row") == std::vector<int>{1, 4, 6, 10, 14, 15}));
  }

  // 6. Full chain + crop groups; equal crops of different parents, distinct explicit labels, and differing PTMs stay separate.
  {
    const auto fullPlusCrop = runJob(
        R"({"name":"fc","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"CDE"}},)"
        R"({"protein":{"id":"B","sequence":"CE","proteinContext":{"residues":["CYS","ASP","GLU"],"indices":[0,2]}}}]})");
    assert((readInts(fullPlusCrop, "entity_id") == std::vector<int>{0, 0, 0, 0, 0}));
    assert((readInts(fullPlusCrop, "sym_id") == std::vector<int>{0, 0, 0, 1, 1}));

    const auto diffParents = runJob(
        R"({"name":"dp","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"CE","proteinContext":{"residues":["CYS","ASP","GLU"],"indices":[0,2]}}},)"
        R"({"protein":{"id":"B","sequence":"CE","proteinContext":{"residues":["CYS","GLY","GLU"],"indices":[0,2]}}}]})");
    assert((readInts(diffParents, "entity_id") == std::vector<int>{0, 0, 1, 1}));
    assert((readInts(diffParents, "sym_id") == std::vector<int>{0, 0, 0, 0}));

    const auto distinctExplicit = runJob(
        R"({"name":"de","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"DE"}},{"protein":{"id":"B","sequence":"DE"}}],)"
        R"("entityByChain":{"A":"e1","B":"e2"}})");
    assert((readInts(distinctExplicit, "entity_id") == std::vector<int>{0, 0, 1, 1}));
    assert((readInts(distinctExplicit, "sym_id") == std::vector<int>{0, 0, 0, 0}));
  }

  // 7. Inconsistent context, entityByChain, and numbering maps are refused.
  expectReject("missing chain in entityByChain",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DE"}},{"protein":{"id":"B","sequence":"DE"}}],"entityByChain":{"A":"1"}})");
  expectReject("placeholder entity label",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DE"}}],"entityByChain":{"A":"?"}})");
  expectReject("conflicting shared entity label",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DE"}},{"protein":{"id":"B","sequence":"DG"}}],"entityByChain":{"A":"1","B":"1"}})");
  expectReject("non-increasing context indices",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DE","proteinContext":{"residues":["ASP","GLU"],"indices":[1,0]}}}]})");
  expectReject("wrong monomer in context",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DE","proteinContext":{"residues":["ALA","GLU"],"indices":[0,1]}}}]})");
  expectReject("unobserved UNK in context",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DE","proteinContext":{"residues":["ASP","UNK","GLU"],"indices":[0,2]}}}]})");
  expectReject("modelResidueNumbering disagrees with proteinContext",
      R"({"name":"b","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"CE","proteinContext":{"residues":["CYS","ASP","GLU"],"indices":[0,2]}}}],"modelResidueNumbering":{"A":[1,2]}})");

  // 8. Sparse atomSiteCharges: two DEK copies, only second overridden (OD2 -1, OE2 -1, NZ 0).
  {
    const auto base = runJob(
        R"({"name":"q","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":["A","B"],"sequence":"DEK"}}]})");
    const auto charged = runJob(
        R"({"name":"q","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":["A","B"],"sequence":"DEK"}}],)"
        R"("atomSiteCharges":[["B",1,"OD2",-1],["B",2,"OE2",-1],["B",3,"NZ",0]]})");
    assert(readInts(base, "entity_id") == readInts(charged, "entity_id"));
    assert(readInts(base, "sym_id") == readInts(charged, "sym_id"));
    assert(readInts(base, "atom_to_token") == readInts(charged, "atom_to_token"));
    assert(readFloats(base, "ref_pos") == readFloats(charged, "ref_pos"));
    const auto q0 = readFloats(base, "ref_charge");
    const auto q1 = readFloats(charged, "ref_charge");
    const auto names = readInts(charged, "ref_atom_name_chars");
    const auto a2t = readInts(charged, "atom_to_token");
    const auto mask = readFloats(charged, "atom_mask");
    int changed = 0;
    for (size_t a = 0; a < mask.size(); ++a) {
      if (mask[a] == 0.f) { assert(q1[a] == 0.f); continue; }
      const int tok = a2t[a];
      const std::string nm = atomNameOf(names, (int)a);
      if (tok == 3 && nm == "OD2") { assert(q0[a] == 0.f && q1[a] == -1.f); ++changed; }
      else if (tok == 4 && nm == "OE2") { assert(q0[a] == 0.f && q1[a] == -1.f); ++changed; }
      else if (tok == 5 && nm == "NZ") { assert(q0[a] == 1.f && q1[a] == 0.f); ++changed; }
      else assert(q0[a] == q1[a]);
    }
    assert(changed == 3);
    expectReject("duplicate atomSiteCharges key",
        R"({"name":"q","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DEK"}}],"atomSiteCharges":[["A",1,"OD2",-1],["A",1,"OD2",0]]})");
    expectReject("missing atomSiteCharges atom",
        R"({"name":"q","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"DEK"}}],"atomSiteCharges":[["A",1,"ZZZ",-1]]})");
  }

  // 9. AXA model adjacency ([1,2,3] vs [1,3,4]) and explicit nonlocal bond survival.
  {
    const auto adj = runJob(
        R"({"name":"x","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"AXA"}}],"modelResidueNumbering":{"A":[1,2,3]}})");
    const auto gap = runJob(
        R"({"name":"x","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"AXA"}}],"modelResidueNumbering":{"A":[1,3,4]}})");
    const auto gapLink = runJob(
        R"({"name":"x","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"AXA"}}],"modelResidueNumbering":{"A":[1,3,4]},"bondedAtomPairs":[[["A",1,"CA"],["A",3,"CA"]]]})");
    assert((readFloats(adj, "token_bonds") == std::vector<float>{0, 1, 0, 1, 0, 1, 0, 1, 0}));
    assert((readFloats(gap, "token_bonds") == std::vector<float>{0, 0, 0, 0, 0, 1, 0, 1, 0}));
    assert((readFloats(gapLink, "token_bonds") == std::vector<float>{0, 0, 1, 0, 0, 1, 1, 1, 0}));
  }

  // 10. Representative atoms: protein CB/CA/CA and RNA/DNA C4/C4/C2/C1'.
  for (const auto& [kind, seq, want] : std::vector<std::tuple<std::string, std::string, std::vector<std::string>>>{
           {"protein", "AGX", {"CB", "CA", "CA"}},
           {"rna", "AGCN", {"C4", "C4", "C2", "C1'"}},
           {"dna", "AGCN", {"C4", "C4", "C2", "C1'"}},
       }) {
    const auto out = exportEsmfold2(Args({"unused-output", "--sequence=" + seq, "--kinds=" + kind}));
    const auto rep = readInts(out, "distogram_atom_idx");
    const auto names = readInts(out, "ref_atom_name_chars");
    std::vector<std::string> got;
    for (int idx : rep) got.push_back(atomNameOf(names, idx));
    assert(got == want);
  }

  // 11. pickAtom fallback for a modified protein residue lacking N and C + atomised LM row repeat.
  {
    const std::string j =
        R"({"name":"nb","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"ASG","modifications":[{"ptmType":"ZNB","ptmPosition":2}],)"
        R"("proteinContext":{"residues":["ALA","ZNB","GLY"],"indices":[0,1,2]}}}],)"
        R"("userCCD":"data_ZNB\n_chem_comp.id ZNB\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nX1 C 0 0 0\nX2 O 1.4 0 0\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nX1 X2 SING\n"})";
    const auto out = runJob(j);
    const auto bonds = readFloats(out, "token_bonds");
    // 4 tokens: A (0), ZNB:X1 (1), ZNB:X2 (2), G (3).
    // Both neighbor backbone bonds fall back to ZNB's first token (1): (0,1) and (1,3), plus intra (1,2).
    assert(bonds.size() == 16);
    assert(bonds[0 * 4 + 1] == 1.f && bonds[1 * 4 + 0] == 1.f);
    assert(bonds[1 * 4 + 3] == 1.f && bonds[3 * 4 + 1] == 1.f);
    assert(bonds[1 * 4 + 2] == 1.f && bonds[2 * 4 + 1] == 1.f);
    assert((readInts(out, "lm/token_to_row") == std::vector<int>{1, 2, 2, 3}));
  }

  // 12. Paired + unpaired MSA validates each query separately before stacking.
  expectReject("bad second query in paired+unpaired MSA",
      R"({"name":"msa","dialect":"alphafold3","version":4,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACE","pairedMsa":">q\nACE\n>p\nADE\n","unpairedMsa":">bad\nAAA\n>u\nAGE\n"}}]})");

  std::cout << "ESMFold2 parity test passed (UNK, crops/context, entityByChain, charges, bonds, C1' rep, pickAtom fallback, MSA)\n";
  return 0;
}
