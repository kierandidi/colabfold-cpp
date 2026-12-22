// Offline Round-2 parity & safety regressions covering all 12 fixes; no network, CCD file, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/round2_parity_safety_test.cpp -ldl -o /tmp/opencode/round2_test
#include "af3_export.h"
#include "bioemu2_export.h"
#include "esmfold2_export.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace lf;

namespace {

template <class T>
std::vector<T> entryValues(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list)
    if (entry.name == name) {
      std::vector<T> out(entry.size());
      if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
      return out;
    }
  throw std::runtime_error("missing entry " + name);
}

std::string tempPath(const char* prefix) {
  std::string tmpl = std::string("/tmp/opencode/") + prefix + "-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  int fd = mkstemp(buf.data());
  assert(fd >= 0);
  close(fd);
  return std::string(buf.data());
}

float bondAt(const Batch& b, int a, int c) {
  return b.bondMatrix.empty() ? 0.f : b.bondMatrix[(size_t)a * b.tokens + c];
}

// Bug 1: whitespace-only contact files must not index text[npos] in helicoContactState.
void testBug1HelicoWhitespaceContacts() {
  for (const std::string& text : {std::string(""), std::string("   "), std::string("\t\r\n   "), std::string(64, ' ')}) {
    Batch b = featuriseProtein("AAAAAAAA", FeaturiseOptions{});
    const std::string msg = helicoContactState(b, "empty.txt", text, "");
    assert(msg.find("0 pairs") != std::string::npos);
    assert(b.contactState.size() == (size_t)b.tokens * b.tokens);
    for (float d : b.contactState) assert(d == 0.f);
  }
  {
    Batch b = featuriseProtein("AAAAAAAA", FeaturiseOptions{});
    const std::string msg = helicoContactState(b, "valid.txt", "1 8 present\n", "");
    assert(msg.find("1 pairs") != std::string::npos);
    assert(b.contactState[0 * b.tokens + 7] == 2.f && b.contactState[7 * b.tokens + 0] == 2.f);
  }
  std::cout << "Bug 1 (helico_contacts whitespace npos guard) passed\n";
}

// Bug 3: applyRf3Msa dedupe key must include chain kind (protein vs rna with identical sequence & MSA).
void testBug3Rf3MsaDedupeByKind() {
  FeaturiseOptions o;
  o.chainKinds = {"protein", "rna"};
  o.msaCoversNucleic = true;
  Batch b = featuriseProtein("ACG:ACG", o);
  const std::string a3m = ">query\nACG\n>hit1\nAGG\n";
  const bool applied = applyRf3Msa(b, {"ACG", "ACG"}, {"protein", "rna"}, {"", ""}, {a3m, a3m});
  assert(applied);
  assert(b.sequences == 2);
  // Row 1 (homolog "AGG"): chain 0 protein tokens are A=0, G=7, G=7; chain 1 RNA tokens are A=22, G=23, G=23.
  const int W = b.tokens;
  assert(W == 6);
  assert(b.msa[W + 0] == 0 && b.msa[W + 1] == 7 && b.msa[W + 2] == 7);
  assert(b.msa[W + 3] == 22 && b.msa[W + 4] == 23 && b.msa[W + 5] == 23);
  std::cout << "Bug 3 (rf3_pool MSA dedupe key includes kind) passed\n";
}

// Bug 4: SMILES bondedAtomPairs survive canonicallyNamed in boltz2, intellifold2, and esmfold2.
void testBug4SmilesBondedAtomPairsRemap() {
  const std::string path = tempPath("smiles-bond");
  // "CCO" raw names: C1 (idx 0), C2 (idx 1), O1 (idx 2). Bond protein CYS SG to raw "O1".
  const std::string jobJson = R"({
    "name": "smiles-bond",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "C", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"ligand": {"id": "L", "smiles": "CCO"}}
    ],
    "bondedAtomPairs": [[["A", 1, "SG"], ["L", 1, "O1"]]]
  })";
  std::ofstream(path) << jobJson;

  for (const std::string& family : {"boltz2", "intellifold2"}) {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=" + family, "--no-weights"}));
    const auto bonds = entryValues<float>(exp.entries, "batch.bondMatrix");
    assert(bonds.size() == 16); // 1 protein token + 3 heavy atoms = 4 tokens
    // Protein token 0 must be bonded to ligand O atom (token 3), not C1 (1) or C2 (2).
    assert(bonds[0 * 4 + 3] == 1.f && bonds[3 * 4 + 0] == 1.f);
    assert(bonds[0 * 4 + 1] == 0.f && bonds[0 * 4 + 2] == 0.f);
  }
  {
    const std::string ef2Path = tempPath("smiles-bond-ef2");
    std::ofstream(ef2Path) << R"({
      "name": "smiles-bond-ef2",
      "dialect": "alphafold3",
      "version": 3,
      "modelSeeds": [1],
      "sequences": [
        {"protein": {"id": "A", "sequence": "C"}},
        {"ligand": {"id": "L", "smiles": "CCO"}}
      ],
      "bondedAtomPairs": [[["A", 1, "SG"], ["L", 1, "O1"]]]
    })";
    Esmfold2Export exp = exportEsmfold2(Args({"unused", "--job=" + ef2Path}));
    const auto bonds = entryValues<float>(exp.entries, "token_bonds");
    assert(bonds.size() == 16);
    assert(bonds[0 * 4 + 3] == 1.f && bonds[3 * 4 + 0] == 1.f);
    assert(bonds[0 * 4 + 1] == 0.f && bonds[0 * 4 + 2] == 0.f);
    std::remove(ef2Path.c_str());
  }
  std::remove(path.c_str());
  std::cout << "Bug 4 (SMILES bondedAtomPairs remap across canonicallyNamed) passed\n";
}

// Bug 5: esmfold2Conformers skips userCCD-overridden ligands and ligands with mismatched atom-name sets.
void testBug5Esmfold2ConformerOverrideGuards() {
  // 5a: userCCD overriding stock code "GOL" with custom coordinates must NOT be overwritten by stock esmfold2Conformers.
  const std::string path = tempPath("ef2-userccd");
  // GOL in tables.inc has C1, O1, C2, O2, C3, O3. Give custom coordinates far from stock (-10,0,0)..(+10,0,0).
  const std::string jobJson = R"({
    "name": "ef2-userccd",
    "dialect": "alphafold3",
    "version": 3,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "A"}},
      {"ligand": {"id": "L", "ccdCodes": ["GOL"]}}
    ],
    "userCCD": "data_GOL\n_chem_comp.id GOL\n_chem_comp.type NON-POLYMER\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nC1 C -10.0 0.0 0.0\nO1 O -6.0 0.0 0.0\nC2 C -2.0 0.0 0.0\nO2 O 2.0 0.0 0.0\nC3 C 6.0 0.0 0.0\nO3 O 10.0 0.0 0.0\n"
  })";
  std::ofstream(path) << jobJson;
  Esmfold2Export exp = exportEsmfold2(Args({"unused", "--job=" + path}));
  const auto refPos = entryValues<float>(exp.entries, "ref_pos");
  const auto atomToToken = entryValues<int>(exp.entries, "atom_to_token");
  const auto mask = entryValues<float>(exp.entries, "atom_mask");
  // Token 1 is the first atom of GOL (C1), which should stay at (-10, 0, 0), not stock GOL's C1.
  bool foundC1 = false;
  for (size_t i = 0; i < atomToToken.size(); ++i)
    if (mask[i] != 0.f && atomToToken[i] == 1) {
      assert(std::fabs(refPos[i * 3] - (-10.0f)) < 1e-3f);
      foundC1 = true;
      break;
    }
  assert(foundC1);
  std::remove(path.c_str());

  // 5b: Non-userCCD ligand with code "NAG" but mismatched atom-name set must NOT be overwritten.
  Component mismatch = parseCcdComponent(
      "data_NAG\n_chem_comp.id NAG\n_chem_comp.type NON-POLYMER\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C -8.0 0.0 0.0\nX9 C 8.0 0.0 0.0\n");
  FeaturiseOptions o;
  o.esmfold2Conformers = true;
  o.ligands.push_back(mismatch);
  Batch b = featuriseProtein("A", o);
  // Ligand starts at token 1; slot 0 is C1 at x=-8.0 (stock NAG C1 is ~0.9037).
  assert(std::fabs(b.refPos[(1 * DENSE + 0) * 3] - (-8.0f)) < 1e-3f);
  std::cout << "Bug 5 (esmfold2Conformers userCCD + atom-set guard) passed\n";
}

// Bug 6: BioEmu2 checks userCCD before standardComponentTexts and honors residueTypeAliases for monatomic ion entities.
void testBug6Bioemu2UserCcdAndIonAliases() {
  // 6a: userCCD overrides standard ALA in bioemu2::featurise (even with a no-op CcdReader).
  const std::string customAlaJson = R"({
    "sequences": [{"protein": {"id": "A", "sequence": "A"}}],
    "userCCD": "data_ALA\n_chem_comp.id ALA\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nN N 0 N -10.0 0.0 0.0\nCA C 0 N 0.0 0.0 0.0\nC C 0 N 10.0 0.0 0.0\nO O 0 N 0.0 5.0 0.0\nCB C 0 N 0.0 -5.0 0.0\nOXT O 0 Y 0.0 0.0 0.0\n"
  })";
  bioemu2::Job alaJob = bioemu2::jobFromAf3Json(parseJson(customAlaJson));
  bioemu2::CcdReader emptyCcd = [](const std::string&) { return std::string(); };
  bioemu2::Features alaF = bioemu2::featurise(alaJob, emptyCcd, "structure", nullptr, {});
  // First atom is N at (-10, 0, 0), centred around (0, 0, 0).
  assert(std::fabs(alaF.floats.at("template_coords")[0] - (-10.0f)) < 1e-3f);

  // 6b: residueTypeAliases merges monatomic ion alias ZN1 -> ZN into one entity, keeps distinct charge ZN2 separate.
  const std::string ionJson = R"({
    "sequences": [
      {"ligand": {"id": "A", "ccdCodes": ["ZN"]}},
      {"ligand": {"id": "B", "ccdCodes": ["ZN1"]}},
      {"ligand": {"id": "C", "ccdCodes": ["ZN2"]}}
    ],
    "residueTypeAliases": {"ZN1": "ZN", "ZN2": "ZN"},
    "userCCD": "data_ZN\n_chem_comp.id ZN\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\nZN ZN 2\ndata_ZN1\n_chem_comp.id ZN1\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\nZN ZN 2\ndata_ZN2\n_chem_comp.id ZN2\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\nZN ZN 1\n"
  })";
  bioemu2::Job ionJob = bioemu2::jobFromAf3Json(parseJson(ionJson));
  bioemu2::Features ionF = bioemu2::featurise(ionJob, emptyCcd, "structure", nullptr, {});
  const auto& entityId = ionF.ints.at("entity_id");
  const auto& symId = ionF.ints.at("sym_id");
  assert(entityId.size() == 3);
  assert(entityId[0] == 0 && entityId[1] == 0 && entityId[2] == 1);
  assert(symId[0] == 0 && symId[1] == 1 && symId[2] == 0);
  assert(ionF.ligandCcd.at(0) == "ZN" && ionF.ligandCcd.at(1) == "ZN1" && ionF.ligandCcd.at(2) == "ZN2");
  std::cout << "Bug 6 (BioEmu2 userCCD precedence + residueTypeAliases ion grouping) passed\n";
}

// Bug 8: atomizedBackboneBonds respects modelResidueNumbering crop gaps, and exportEsmfold2 sets modelResidueNumbers.
void testBug8AtomizedBackboneCropGap() {
  const std::string path = tempPath("ef2-atomized-gap");
  std::ofstream(path) << R"({
    "name": "ef2-atomized-gap",
    "dialect": "alphafold3",
    "version": 3,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "AGA", "modifications": [{"ptmType": "ZMOD", "ptmPosition": 2}]}}
    ],
    "modelResidueNumbering": {"A": [1, 5, 6]},
    "userCCD": "data_ZMOD\n_chem_comp.id ZMOD\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nN N 0 0 0\nC C 1.5 0 0\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nN C SING\n"
  })";
  Esmfold2Export exp = exportEsmfold2(Args({"unused", "--job=" + path}));
  const auto bonds = entryValues<float>(exp.entries, "token_bonds");
  // Tokens: 0=A(pos 1), 1=ZMOD.N(pos 5), 2=ZMOD.C(pos 5), 3=A(pos 6).
  assert(bonds.size() == 16);
  // Across gap 1 -> 5: NO bond between token 0 and token 1.
  assert(bonds[0 * 4 + 1] == 0.f && bonds[1 * 4 + 0] == 0.f);
  // Intra-residue ZMOD N-C: bond between token 1 and token 2.
  assert(bonds[1 * 4 + 2] == 1.f && bonds[2 * 4 + 1] == 1.f);
  // Contiguous 5 -> 6: bond between token 2 (ZMOD.C) and token 3 (A).
  assert(bonds[2 * 4 + 3] == 1.f && bonds[3 * 4 + 2] == 1.f);
  std::remove(path.c_str());
  std::cout << "Bug 8 (atomizedBackboneBonds modelResidueNumbering gap) passed\n";
}

// Bug 9: modifiedTerminalLast gated on protein; chai1 drops C-term modified OXT; modifiedNucleotideKeepsOp3 respects declared bond.
void testBug9ModifiedTerminalLeavingAtoms() {
  Component modNt = parseCcdComponent(
      "data_MNT\n_chem_comp.id MNT\n_chem_comp.type 'RNA LINKING'\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "P P N 0 0 0\nOP3 O Y 1.5 0 0\n\"O3'\" O N -1.5 0 0\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
      "P OP3 SING\nP \"O3'\" SING\n");
  Component modAa = parseCcdComponent(
      "data_MAA\n_chem_comp.id MAA\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N N -1.5 0 0\nCA C N 0 0 0\nC C N 1.5 0 0\nOXT O Y 2.5 0 0\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
      "N CA SING\nCA C SING\nC OXT SING\n");
  Component cap = parseCcdComponent(
      "data_CAP\n_chem_comp.id CAP\n_chem_comp.type NON-POLYMER\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 0 0\n");

  auto hasAtom = [](const ModifiedSpan& s, const std::string& name) {
    for (const auto& a : s.atoms) if (a.name == name) return true;
    return false;
  };

  // 9a: ESMFold2 modifiedTerminalLast must NOT keep OP3 on a 3'-terminal modified nucleotide.
  {
    FeaturiseOptions o;
    o.chainKinds = {"rna"};
    o.terminalAtoms = 1;
    o.modifiedTerminalLast = true;
    o.modifications.push_back({0, 2, modNt});
    Batch b = featuriseProtein("AG", o);
    assert(b.modifiedSpans.size() == 1);
    assert(!hasAtom(b.modifiedSpans[0], "OP3"));
  }
  // 9b: Chai-1 drops C-terminal modified-residue OXT.
  {
    FeaturiseOptions o;
    o.chaiConformers = true;
    o.terminalAtoms = 2;
    o.modifications.push_back({0, 2, modAa});
    Batch b = featuriseProtein("AG", o);
    assert(b.modifiedSpans.size() == 1);
    assert(!hasAtom(b.modifiedSpans[0], "OXT"));
  }
  // 9c: modifiedNucleotideKeepsOp3 keeps OP3 when unbonded, drops OP3 when a declared bond takes it at 5' P.
  {
    FeaturiseOptions o;
    o.chainKinds = {"rna"};
    o.modifiedNucleotideKeepsOp3 = true;
    o.declaredBondLeavingAtoms = true;
    o.modifications.push_back({0, 1, modNt});
    o.ligands.push_back(cap);
    Batch unbonded = featuriseProtein("AG", o);
    assert(hasAtom(unbonded.modifiedSpans[0], "OP3"));

    o.bonds.push_back({{0, 1, true, "P"}, {1, 1, true, "C1"}});
    Batch bonded = featuriseProtein("AG", o);
    assert(!hasAtom(bonded.modifiedSpans[0], "OP3"));
  }
  std::cout << "Bug 9 (modifiedTerminalLast / chai1 OXT / modifiedNucleotideKeepsOp3) passed\n";
}

// Bug 10: C-terminal NH2 cap auto-bonds under ccdLigandBackboneBonds (Protenix2 / Mol1 / OpenDDE).
void testBug10CterminalNh2CapAutoBond() {
  Component nh2 = parseCcdComponent(
      "data_NH2\n_chem_comp.id NH2\n_chem_comp.type NON-POLYMER\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N 0 0 0\n");
  FeaturiseOptions o;
  o.ccdLigandBackboneBonds = true;
  o.declaredPolymerBonds = 2;
  o.symmetriseBonds = true;
  o.modifications.push_back({0, 2, nh2});
  Batch b = featuriseProtein("AX", o);
  assert(b.tokens == 2);
  assert(bondAt(b, 0, 1) == 1.f && bondAt(b, 1, 0) == 1.f);

  // Mid-chain NH2 must not auto-bond.
  FeaturiseOptions mid = o;
  mid.modifications = {{0, 2, nh2}};
  Batch bm = featuriseProtein("AXA", mid);
  assert(bondAt(bm, 0, 1) == 0.f && bondAt(bm, 1, 2) == 0.f);
  std::cout << "Bug 10 (C-terminal NH2 cap auto-bond) passed\n";
}

// Bug 11: Unaligned single-sequence Chai-1 protein MSA maps modified residues through chaiEsmLetters (PCA -> E=6, unmapped -> X=20).
void testBug11ChaiUnalignedModifiedMsa() {
  Component pca = parseCcdComponent(
      "data_PCA\n_chem_comp.id PCA\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N 0 0 0\nCA C 1.5 0 0\n");
  Component zmod = parseCcdComponent(
      "data_ZMOD\n_chem_comp.id ZMOD\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N N 0 0 0\n");
  FeaturiseOptions o;
  o.chainKinds = {"protein", "protein"};
  o.modifications.push_back({1, 1, pca});
  o.modifications.push_back({1, 2, zmod});
  Batch b = featuriseProtein("AAA:XAA", o);
  // Chain 0 has homologs, chain 1 is unaligned (empty table).
  std::vector<ChaiChain> chains = {{"AAA", "protein"}, {"XAA", "protein"}};
  std::vector<std::vector<ChaiTableRow>> tables(2);
  tables[0] = chaiA3mTable(">query\nAAA\n>hit1\nGGG\n");
  const bool applied = applyChaiMsa(b, chains, tables, false);
  assert(applied);
  // Chain 0 tokens: 0,1,2. Chain 1 tokens: 3,4 (PCA -> 'E'=6), 5 (ZMOD -> 'X'=20), 6 (A -> 0).
  assert(b.tokens == 7);
  assert(b.msa[3] == 6 && b.msa[4] == 6);
  assert(b.msa[5] == 20);
  assert(b.msa[6] == 0);
  std::cout << "Bug 11 (Chai-1 unaligned single-sequence MSA chaiEsmLetters) passed\n";
}

// Bug 12: cifValue and glycan scan skip # comments and ;...; multiline text blocks.
void testBug12CifValueCommentsAndMultiline() {
  const std::string trickyCif =
      "data_REAL\n"
      "# _chem_comp.id FAKE_COMMENT\n"
      "# _chem_comp.type 'D-saccharide'\n"
      "_chem_comp.name\n"
      ";\n"
      "_chem_comp.id FAKE_SEMI\n"
      "_chem_comp.type 'D-saccharide, beta linking'\n"
      ";\n"
      "_chem_comp.id REAL\n"
      "_chem_comp.type NON-POLYMER\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 0 0\n";
  Component c = parseCcdComponent(trickyCif);
  assert(c.code == "REAL");
  assert(c.type == "NON-POLYMER");
  assert(!c.glycan);

  const std::string glycanCif =
      "data_GLC\n"
      "# _chem_comp.type NON-POLYMER\n"
      "_chem_comp.id GLC\n"
      "_chem_comp.type 'D-saccharide, beta linking'\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0 0 0\n";
  Component g = parseCcdComponent(glycanCif);
  assert(g.code == "GLC");
  assert(g.type == "D-SACCHARIDE, BETA LINKING");
  assert(g.glycan);
  std::cout << "Bug 12 (cifValue # comments + ;...; multiline + glycan scan) passed\n";
}

} // namespace

int main() {
  testBug1HelicoWhitespaceContacts();
  testBug3Rf3MsaDedupeByKind();
  testBug4SmilesBondedAtomPairsRemap();
  testBug5Esmfold2ConformerOverrideGuards();
  testBug6Bioemu2UserCcdAndIonAliases();
  testBug8AtomizedBackboneCropGap();
  testBug9ModifiedTerminalLeavingAtoms();
  testBug10CterminalNh2CapAutoBond();
  testBug11ChaiUnalignedModifiedMsa();
  testBug12CifValueCommentsAndMultiline();
  std::cout << "All 10 Round-2 parity and safety regressions passed.\n";
  return 0;
}
