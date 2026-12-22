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

int metaInt(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list)
    if (entry.kind == 'm' && entry.name == name) return std::stoi(entry.value);
  throw std::runtime_error("missing meta " + name);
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

const char* kMseUserCcd =
    "data_MSE\n"
    "_chem_comp.id MSE\n"
    "_chem_comp.type 'L-PEPTIDE LINKING'\n"
    "_chem_comp.mon_nstd_parent_comp_id MET\n"
    "loop_\n"
    "_chem_comp_atom.atom_id\n"
    "_chem_comp_atom.type_symbol\n"
    "_chem_comp_atom.charge\n"
    "_chem_comp_atom.pdbx_leaving_atom_flag\n"
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
    "N N 0 N -1.458 0.0 0.0\n"
    "CA C 0 N 0.0 0.0 0.0\n"
    "C C 0 N 1.525 0.0 0.0\n"
    "O O 0 N 2.1 1.0 0.0\n"
    "CB C 0 N 0.0 -1.5 0.0\n"
    "CG C 0 N 0.0 -3.0 0.0\n"
    "SE SE 0 N 0.0 -4.8 0.0\n"
    "CE C 0 N 1.8 -4.8 0.0\n"
    "OXT O 0 Y 2.1 -1.0 0.0\n"
    "loop_\n"
    "_chem_comp_bond.atom_id_1\n"
    "_chem_comp_bond.atom_id_2\n"
    "_chem_comp_bond.value_order\n"
    "N CA SING\nCA C SING\nC O DOUB\nCA CB SING\nCB CG SING\nCG SE SING\nSE CE SING\nC OXT SING\n";

// Fix 1: MSE 16-model policy (AF3 1-token MSE, mseToMet -> MET + SE->SD bond remap, atomizeMse -> 8 tokens).
void testFix1MseMatrix() {
  const std::string path = tempPath("fix1-mse");
  std::ofstream(path) << R"({
    "name": "fix1-mse",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "AMA", "unpairedMsa": "", "pairedMsa": "", "templates": [],
                   "modifications": [{"ptmType": "MSE", "ptmPosition": 2}]}},
      {"ligand": {"id": "L", "smiles": "C"}}
    ],
    "bondedAtomPairs": [[["A", 2, "SE"], ["L", 1, "C1"]]],
    "userCCD": ")" << std::regex_replace(std::string(kMseUserCcd), std::regex("\n"), "\\n") << R"("
  })";
  // alphafold3: 1-token MSE, aatype=MET(12), Se(34) present, no self-bond, MET profile.
  {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=alphafold3", "--no-weights"}));
    assert(exp.tokens == 4);
    const auto aatype = entryValues<int>(exp.entries, "batch.aatype");
    const auto elem = entryValues<int>(exp.entries, "batch.refElement");
    const auto mask = entryValues<float>(exp.entries, "batch.refMask");
    const auto bonds = entryValues<float>(exp.entries, "batch.bondMatrix");
    const auto prof = entryValues<float>(exp.entries, "batch.profile");
    assert(aatype[1] == 12);
    assert(bonds[1 * 4 + 1] == 0.f);
    assert(bonds[1 * 4 + 3] == 1.f);
    assert(prof[1 * RESTYPES + 12] == 1.f && prof[1 * RESTYPES + 20] == 0.f);
    bool hasSe = false;
    for (int s = 0; s < 24; ++s) if (mask[1 * 24 + s] > 0 && elem[1 * 24 + s] == 34) hasSe = true;
    assert(hasSe);
  }
  // C-terminal MSE in alphafold3 keeps OXT (9 heavy atoms) and preserves MET in query-only profile.
  {
    Component mse = parseCcdComponent(kMseUserCcd);
    FeaturiseOptions o;
    o.ccdRestype = true;
    o.modifications.push_back({0, 2, mse});
    Batch b = featuriseProtein("AM", o);
    assert(b.tokens == 2 && b.modifiedSpans.size() == 1 && b.modifiedSpans[0].oneToken);
    assert(b.modifiedSpans[0].atoms.size() == 9);
    assert(b.profile[1 * RESTYPES + 12] == 1.f && b.profile[1 * RESTYPES + 20] == 0.f);
  }
  // mseToMet (boltz2, protenix2, intellifold2): canonical MET (S=16, no Se=34), SE->SD bond remap succeeds.
  for (const std::string& fam : {"boltz2", "protenix2", "intellifold2"}) {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=" + fam, "--no-weights"}));
    assert(exp.tokens == 4);
    const auto aatype = entryValues<int>(exp.entries, "batch.aatype");
    const auto elem = entryValues<int>(exp.entries, "batch.refElement");
    const auto mask = entryValues<float>(exp.entries, "batch.refMask");
    const auto bonds = entryValues<float>(exp.entries, "batch.bondMatrix");
    assert(aatype[1] == 12);
    assert(bonds[1 * 4 + 3] == 1.f && bonds[3 * 4 + 1] == 1.f);
    bool hasS = false, hasSe = false;
    for (int s = 0; s < 24; ++s) if (mask[1 * 24 + s] > 0) {
      if (elem[1 * 24 + s] == 16) hasS = true;
      if (elem[1 * 24 + s] == 34) hasSe = true;
    }
    assert(hasS && !hasSe);
  }
  // atomizeMse (rosettafold3, openbind0, chai1): 8 atom tokens for MSE -> 1 + 8 + 1 + 1 = 11 tokens.
  for (const std::string& fam : {"rosettafold3", "openbind0", "chai1"}) {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=" + fam, "--no-weights"}));
    assert(exp.tokens == 11);
  }
  std::remove(path.c_str());
  std::cout << "Fix 1 (MSE 16-model matrix) passed\n";
}

// Fix 2: Protenix-family dedupUnpairedMsa deduplicates unpaired MSA ignoring lowercase insertions.
void testFix2DedupUnpairedMsa() {
  assert(familyFor("protenix2").dedupUnpairedMsa);
  assert(familyFor("mol1").dedupUnpairedMsa);
  assert(familyFor("opendde").dedupUnpairedMsa);
  assert(familyFor("opendde_v2").dedupUnpairedMsa);
  assert(!familyFor("alphafold3").dedupUnpairedMsa);
  assert(!familyFor("boltz2").dedupUnpairedMsa);

  Alignment aln;
  aln.present = true;
  aln.single = ">q\nAAAA\n>dup_ins\nAaaAAA\n>h1\nAGGG\n>dup_h1\nAbbbGGG\n";
  MsaRows noDedup = af3MsaFromA3m(aln, nullptr, 0, nullptr, false, false, false, 0, nullptr, false);
  MsaRows dedup = af3MsaFromA3m(aln, nullptr, 0, nullptr, false, false, false, 0, nullptr, true);
  assert(noDedup.msa.size() == 4);
  assert(dedup.msa.size() == 2);
  assert(dedup.profileMsa.size() == 2);
  assert(dedup.msa[0] == std::vector<int8_t>({0, 0, 0, 0}));
  assert(dedup.deletionMatrix[0] == std::vector<uint8_t>({0, 0, 0, 0}));
  assert(dedup.msa[1] == std::vector<int8_t>({0, 7, 7, 7}));
  assert(dedup.deletionMatrix[1] == std::vector<uint8_t>({0, 0, 0, 0}));
  std::cout << "Fix 2 (Protenix-family dedupUnpairedMsa) passed\n";
}

// Fix 3: alphafold3 ignores userCCD mon_nstd_parent_comp_id for unknown modified residues (-> UNK=20).
void testFix3Af3UserCcdParentLookup() {
  const std::string path = tempPath("fix3-zmd");
  std::ofstream(path) << R"({
    "name": "fix3-zmd",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "AKA", "unpairedMsa": "", "pairedMsa": "", "templates": [],
                   "modifications": [{"ptmType": "ZMD", "ptmPosition": 2}]}}
    ],
    "userCCD": "data_ZMD\n_chem_comp.id ZMD\n_chem_comp.type 'L-PEPTIDE LINKING'\n_chem_comp.mon_nstd_parent_comp_id LYS\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nN N 0 0 0\nCA C 1.5 0 0\nC C 3.0 0 0\n"
  })";
  Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=alphafold3", "--no-weights"}));
  const auto aatype = entryValues<int>(exp.entries, "batch.aatype");
  const auto prof = entryValues<float>(exp.entries, "batch.profile");
  // Tokens: 0=A, 1..3=ZMD atoms, 4=A.
  assert(exp.tokens == 5);
  for (int t = 1; t <= 3; ++t) {
    assert(aatype[t] == 20);
    assert(prof[t * RESTYPES + 20] == 1.f && prof[t * RESTYPES + 11] == 0.f);
  }
  std::remove(path.c_str());
  std::cout << "Fix 3 (alphafold3 userCCD parent -> UNK=20) passed\n";
}

// Fix 4: boltz2 >24-atom modified residue refuses without --wide-tokens and widens to D=32 with --wide-tokens.
void testFix4Boltz2WideTokensSafety() {
  std::string ccd = "data_BIG\n_chem_comp.id BIG\n_chem_comp.type 'L-PEPTIDE LINKING'\nloop_\n"
                    "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
                    "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
  for (int i = 0; i < 25; ++i)
    ccd += "C" + std::to_string(i + 1) + " C " + std::to_string(i) + ".0 0.0 0.0\n";
  const std::string path = tempPath("fix4-big");
  std::ofstream(path) << R"({
    "name": "fix4-big",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "AGA", "unpairedMsa": "", "pairedMsa": "", "templates": [],
                   "modifications": [{"ptmType": "BIG", "ptmPosition": 2}]}}
    ],
    "userCCD": ")" << std::regex_replace(ccd, std::regex("\n"), "\\n") << R"("
  })";
  bool threw = false;
  try {
    exportAf3(Args({"unused", "--job=" + path, "--family=boltz2", "--no-weights"}));
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("wide-tokens") != std::string::npos;
  }
  assert(threw);
  Af3Export wide = exportAf3(Args({"unused", "--job=" + path, "--family=boltz2", "--no-weights", "--wide-tokens"}));
  assert(metaInt(wide.entries, "batch.dense") == 32);
  const auto mask = entryValues<float>(wide.entries, "batch.refMask");
  int count = 0;
  for (int s = 0; s < 32; ++s) if (mask[1 * 32 + s] > 0) ++count;
  assert(count == 25);
  std::remove(path.c_str());
  std::cout << "Fix 4 (boltz2 >24-atom refusal without --wide-tokens) passed\n";
}

// Fix 5: RF3 sym_id renumbering sorts final pn_unit_iid lexicographically (not encounter order).
void testFix5Rf3SymIdLexSort() {
  const std::string path = tempPath("fix5-rf3-sym");
  // Homodimer A, B + ligands C, D. A bonds to D ("D_1"), B bonds to C ("C_1").
  // Lex order of entity 1 units: A_1 -> 1, B_1 -> 2, C_1 -> 3 (B's moved Cys), D_1 -> 4 (A's moved Cys).
  std::ofstream(path) << R"({
    "name": "fix5-rf3-sym",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": ["A", "B"], "sequence": "ACA", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"ligand": {"id": "C", "smiles": "C"}},
      {"ligand": {"id": "D", "smiles": "CC"}}
    ],
    "bondedAtomPairs": [
      [["A", 2, "SG"], ["D", 1, "C1"]],
      [["B", 2, "SG"], ["C", 1, "C1"]]
    ]
  })";
  Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=rosettafold3", "--no-weights"}));
  const auto asym = entryValues<int>(exp.entries, "batch.asymId");
  const auto sym = entryValues<int>(exp.entries, "batch.symId");
  const auto outAsym = entryValues<int>(exp.entries, "batch.outputAsymId");
  // Token 0: A.1 (asym 1, sym 1). Tokens 1..6: A.2 (6 heavy atoms, moved to D, asym 4 -> sym 4). Token 7: A.3.
  // Token 8: B.1 (asym 2, sym 2). Tokens 9..14: B.2 (6 heavy atoms, moved to C, asym 3 -> sym 3). Token 15: B.3.
  assert(outAsym[0] == 1 && asym[0] == 1 && sym[0] == 1);
  assert(outAsym[1] == 1 && asym[1] == 4 && sym[1] == 4);
  assert(outAsym[7] == 1 && asym[7] == 1 && sym[7] == 1);
  assert(outAsym[8] == 2 && asym[8] == 2 && sym[8] == 2);
  assert(outAsym[9] == 2 && asym[9] == 3 && sym[9] == 3);
  std::remove(path.c_str());
  std::cout << "Fix 5 (RF3 sym_id pn_unit_iid lexicographical sort) passed\n";
}

// Fix 6: metalc coordination bonds accepted on ordinary AF3 JSON, excluded from covalent bonds/leaving/non-RF3 atomization,
// included in RF3 atomizeLigandBonded + pn_unit reassignment.
void testFix6MetalcBonds() {
  const std::string path = tempPath("fix6-metalc");
  std::ofstream(path) << R"({
    "name": "fix6-metalc",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "A", "sequence": "ACA", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"ligand": {"id": "Z", "ccdCodes": ["ZN"]}}
    ],
    "bondedAtomPairs": [[["A", 2, "SG"], ["Z", 1, "ZN"]]],
    "bondedAtomTypes": ["metalc"],
    "userCCD": "data_ZN\n_chem_comp.id ZN\n_chem_comp.type NON-POLYMER\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\nZN ZN 2 0 0 0\n"
  })";
  auto hasEntry = [](const Entries& e, const std::string& name) {
    for (const auto& item : e.list) if (item.name == name) return true;
    return false;
  };
  // alphafold3, openbind0, boltz2: accepted, not atomized (4 tokens), no covalent bondMatrix entry.
  for (const std::string& fam : {"alphafold3", "openbind0", "boltz2"}) {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=" + fam, "--no-weights"}));
    assert(exp.tokens == 4);
    assert(!hasEntry(exp.entries, "batch.bondMatrix"));
  }
  // rosettafold3: accepted, internal Cys(pos 2) atomized (6 heavy atoms), moved to Z's asymId (2),
  // and coordination bond retained symmetrically in token_bonds (matching RF3 _add_declared_bonds).
  {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=rosettafold3", "--no-weights"}));
    assert(exp.tokens == 1 + 6 + 1 + 1);
    const auto asym = entryValues<int>(exp.entries, "batch.asymId");
    const auto bonds = entryValues<float>(exp.entries, "batch.bondMatrix");
    assert(asym[0] == 1 && asym[1] == 2 && asym[7] == 1 && asym[8] == 2);
    int znLinks = 0;
    for (int t = 1; t <= 6; ++t) {
      assert(bonds[t * exp.tokens + 8] == bonds[8 * exp.tokens + t]);
      if (bonds[t * exp.tokens + 8] == 1.f) ++znLinks;
    }
    assert(znLinks == 1);
  }
  std::remove(path.c_str());
  std::cout << "Fix 6 (metalc coordination bond handling) passed\n";
}

// Fix 7: template prefilter (<10 res / date cutoff / coordinateTarget bypass), whole-chain NW realign, OpenBind0 ranking.
void testFix7TemplatePolicy() {
  auto makeCif = [](const std::string& seq, const std::string& date) {
    static const std::map<char, std::string> k3 = {
        {'A', "ALA"}, {'C', "CYS"}, {'D', "ASP"}, {'E', "GLU"}, {'F', "PHE"},
        {'G', "GLY"}, {'H', "HIS"}, {'I', "ILE"}, {'K', "LYS"}, {'L', "LEU"}, {'M', "MET"}};
    std::string s = "data_T\n";
    if (!date.empty()) s += "_pdbx_audit_revision_history.revision_date " + date + "\n";
    s += "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
         "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
         "_atom_site.occupancy\n";
    int id = 1;
    for (size_t i = 0; i < seq.size(); ++i) {
      std::string r = k3.at(seq[i]);
      double x = (double)i * 3.8;
      s += "ATOM " + std::to_string(id++) + " N " + r + " A " + std::to_string(i + 1) + " " + std::to_string(x) + " 0 0 1\n";
      s += "ATOM " + std::to_string(id++) + " CA " + r + " A " + std::to_string(i + 1) + " " + std::to_string(x + 1) + " 1 0 1\n";
      s += "ATOM " + std::to_string(id++) + " C " + r + " A " + std::to_string(i + 1) + " " + std::to_string(x + 2) + " 0 0 1\n";
      if (seq[i] != 'G')
        s += "ATOM " + std::to_string(id++) + " CB " + r + " A " + std::to_string(i + 1) + " " + std::to_string(x + 1) + " 2 0 1\n";
    }
    return s;
  };
  const std::string cif7 = makeCif("ACDEFGH", "2020-01-01");
  const std::string path = tempPath("fix7-tpl");
  std::ofstream(path) << R"({
    "name": "fix7-tpl",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [{
      "protein": {
        "id": "A", "sequence": "ACDEFGH", "unpairedMsa": "", "pairedMsa": "",
        "templates": [{"mmcif": ")" << std::regex_replace(cif7, std::regex("\n"), "\\n") << R"(",
                       "queryIndices": [0,1,2,3,4], "templateIndices": [0,1,2,3,4]}]
      }
    }]
  })";
  // protenix2: prefilter drops <10-res hit -> empty slot (all 21).
  {
    Af3Export px = exportAf3(Args({"unused", "--job=" + path, "--family=protenix2", "--no-weights"}));
    const auto aa = entryValues<int>(px.entries, "template.0.aatype");
    assert(aa[0] == 21 && aa[6] == 21);
  }
  // boltz2 & openbind0: realign='whole_chain' aligns all 7 residues (positions 5,6 covered!).
  for (const std::string& fam : {"boltz2", "openbind0"}) {
    Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=" + fam, "--no-weights"}));
    const auto aa = entryValues<int>(exp.entries, "template.0.aatype");
    assert(aa[0] == 0 && aa[5] == 7 && aa[6] == 8);
  }
  // alphafold3: honors 5-residue mapping (positions 5,6 stay gap=21).
  {
    Af3Export af3 = exportAf3(Args({"unused", "--job=" + path, "--family=alphafold3", "--no-weights"}));
    const auto aa = entryValues<int>(af3.entries, "template.0.aatype");
    assert(aa[0] == 0 && aa[4] == 13 && aa[5] == 21 && aa[6] == 21);
  }
  // coordinateTarget bypasses prefilter on protenix2.
  const std::string ctPath = tempPath("fix7-ct");
  std::ofstream(ctPath) << R"({
    "name": "fix7-ct",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [{
      "protein": {
        "id": "A", "sequence": "ACDEFGH", "unpairedMsa": "", "pairedMsa": "",
        "templates": [{"mmcif": ")" << std::regex_replace(cif7, std::regex("\n"), "\\n") << R"(",
                       "coordinateTarget": true,
                       "queryIndices": [0,1,2,3,4], "templateIndices": [0,1,2,3,4]}]
      }
    }]
  })";
  {
    Af3Export px = exportAf3(Args({"unused", "--job=" + ctPath, "--family=protenix2", "--no-weights"}));
    const auto aa = entryValues<int>(px.entries, "template.0.aatype");
    assert(aa[0] == 0 && aa[4] == 13 && aa[5] == 21);
  }
  // openbind0 templateRank: sorts higher-scoring template first and drops <0.1 score.
  const std::string rankPath = tempPath("fix7-rank");
  const std::string lowCif = makeCif("MMMMMMMMMM", "2020-01-01");
  const std::string midCif = makeCif("ACDEFMMMMM", "2020-01-01");
  const std::string highCif = makeCif("ACDEFGHIKL", "2020-01-01");
  std::ofstream(rankPath) << R"({
    "name": "fix7-rank",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [{
      "protein": {
        "id": "A", "sequence": "ACDEFGHIKL", "unpairedMsa": "", "pairedMsa": "",
        "templates": [
          {"mmcif": ")" << std::regex_replace(lowCif, std::regex("\n"), "\\n") << R"(", "queryIndices": [0], "templateIndices": [0]},
          {"mmcif": ")" << std::regex_replace(midCif, std::regex("\n"), "\\n") << R"(", "queryIndices": [0], "templateIndices": [0]},
          {"mmcif": ")" << std::regex_replace(highCif, std::regex("\n"), "\\n") << R"(", "queryIndices": [0], "templateIndices": [0]}
        ]
      }
    }]
  })";
  {
    Af3Export ob = exportAf3(Args({"unused", "--job=" + rankPath, "--family=openbind0", "--no-weights"}));
    const auto aa0 = entryValues<int>(ob.entries, "template.0.aatype");
    const auto aa1 = entryValues<int>(ob.entries, "template.1.aatype");
    assert(aa0[9] == 10 && aa1[9] == 12);
    assert(metaInt(ob.entries, "template.passes") == 3);
  }
  std::remove(path.c_str());
  std::remove(ctPath.c_str());
  std::remove(rankPath.c_str());
  std::cout << "Fix 7 (template prefilter / whole_chain realign / rank / coordinateTarget) passed\n";
}

// Fix 8: chainIdInt sorting of polymer and ligand chains keeps bonds, templates, and numbering aligned.
void testFix8ChainSorting() {
  assert(chainIdInt("A") == 1 && chainIdInt("Z") == 26 && chainIdInt("AA") == 27 && chainIdInt("BA") == 28);
  const std::string path = tempPath("fix8-sort");
  std::ofstream(path) << R"({
    "name": "fix8-sort",
    "dialect": "alphafold3",
    "version": 4,
    "modelSeeds": [1],
    "sequences": [
      {"protein": {"id": "B", "sequence": "CC", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"protein": {"id": "A", "sequence": "AG", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
      {"ligand": {"id": "Z", "smiles": "O"}},
      {"ligand": {"id": "AA", "smiles": "N"}},
      {"ligand": {"id": "F", "smiles": "C"}}
    ],
    "modelResidueNumbering": {"B": [10, 11], "A": [1, 2]},
    "bondedAtomPairs": [[["B", 1, "SG"], ["F", 1, "C1"]]]
  })";
  Af3Export exp = exportAf3(Args({"unused", "--job=" + path, "--family=alphafold3", "--no-weights"}));
  assert(exp.chainIds == (std::vector<std::string>{"A", "B", "F", "Z", "AA"}));
  const auto aatype = entryValues<int>(exp.entries, "batch.aatype");
  const auto resIdx = entryValues<int>(exp.entries, "batch.residueIndex");
  const auto bonds = entryValues<float>(exp.entries, "batch.bondMatrix");
  assert(exp.tokens == 7);
  assert(aatype[0] == 0 && aatype[1] == 7 && aatype[2] == 4 && aatype[3] == 4);
  assert(resIdx[0] == 1 && resIdx[1] == 2 && resIdx[2] == 10 && resIdx[3] == 11);
  assert(bonds[2 * 7 + 4] == 1.f && bonds[0 * 7 + 4] == 0.f);
  std::remove(path.c_str());
  std::cout << "Fix 8 (chainIdInt sorting + alignment of bonds/numbering) passed\n";
}

// Fix 9: Boltz2 contact table class bounds check + multi-token Constraint::Contact iteration.
void testFix9Boltz2ConstraintSafety() {
  const int C = 2;
  std::vector<float> fw(C, 0.f), fb(C, 0.f), ew((4 + C) * C, 0.f), eb(C, 0.f), unspec(C, 1.f), unsel(C, 2.f);
  for (float bad : {5.f, 9.f}) {
    bool threw = false;
    try {
      boltz2ContactTable({bad}, {6.f}, fw.data(), fb.data(), ew.data(), eb.data(), unspec.data(), unsel.data(), C);
    } catch (const std::exception&) {
      threw = true;
    }
    assert(threw);
  }
  auto ok = boltz2ContactTable({0.f, 1.f, 2.f, 3.f, 4.f}, {0.f, 0.f, 6.f, 6.f, 6.f},
                               fw.data(), fb.data(), ew.data(), eb.data(), unspec.data(), unsel.data(), C);
  assert(ok.entries == 5);

  ConstraintTokens tok;
  tok.tokens = 5;
  tok.polymerChains = 2;
  tok.asym = {0, 0, 1, 1, 1};
  tok.residue = {1, 1, 1, 1, 1};
  tok.names.resize(5);
  Constraint c;
  c.kind = Constraint::Contact;
  c.token1 = {0, 1, false, ""};
  c.token2 = {1, 1, false, ""};
  c.maxDistance = 6.0;
  std::vector<int> classes;
  std::vector<float> threshold;
  boltz2ConstraintFeatures(tok, {c}, classes, threshold);
  int pairs = 0;
  for (int i = 0; i < 2; ++i)
    for (int j = 2; j < 5; ++j) {
      assert(classes[(size_t)i * 5 + j] == CC_CONTACT && classes[(size_t)j * 5 + i] == CC_CONTACT);
      assert(threshold[(size_t)i * 5 + j] == 6.f);
      ++pairs;
    }
  assert(pairs == 6);
  std::cout << "Fix 9 (boltz2ContactTable bounds check + multi-token Contact) passed\n";
}

// Fix 10: ESMFold2 ligandAllLeavingWhenBonded, DNA/RNA freeResidue, RF3 ligand aatype, BioEmu2 cyclic/templates/metalc.
void testFix10FinalParityChecks() {
  // 1. ligandAllLeavingWhenBonded: ESMFold2 strips ALL leaving atoms on a bonded ligand (even non-adjacent ones).
  {
    Component lig = parseCcdComponent(
        "data_LGX\n_chem_comp.id LGX\n_chem_comp.type NON-POLYMER\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 N 0.0 0.0 0.0\nC2 C 0 N 1.5 0.0 0.0\nO1 O 0 Y 0.0 1.4 0.0\nO2 O 0 Y 2.9 0.0 0.0\n"
        "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
        "C1 C2 SING\nC1 O1 SING\nC2 O2 SING\n");
    FeaturiseOptions o;
    o.declaredBondLeavingAtoms = true;
    o.ligands = {lig};
    o.bonds.push_back({{0, 1, true, "CB"}, {1, 1, true, "C1"}});
    // Default (Protenix): drops only O1 (adjacent to C1), keeps O2 -> 2 protein + 3 ligand = 5 tokens.
    Batch px = featuriseProtein("AA", o);
    assert(px.tokens == 5);
    // ligandAllLeavingWhenBonded (ESMFold2): drops both O1 and O2 -> 2 protein + 2 ligand = 4 tokens.
    o.ligandAllLeavingWhenBonded = true;
    Batch ef2 = featuriseProtein("AA", o);
    assert(ef2.tokens == 4);
  }
  // 2. DNA/RNA freeResidue under ccdLigandRestype: unbonded DA/A ligand becomes 1 nucleotide token.
  {
    Component rnaA = parseCcdComponent(
        "data_A\n_chem_comp.id A\n_chem_comp.type 'RNA LINKING'\n_chem_comp.one_letter_code A\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "P P 0 0 0 0\nO5' O 0 1 0 0\nC1' C 0 2 0 0\n");
    FeaturiseOptions o;
    o.ccdRestype = true;
    o.ccdLigandRestype = true;
    o.ligands = {rnaA};
    Batch b = featuriseProtein("AA", o);
    assert(b.tokens == 3);
    assert(b.isRna[2] == 1 && b.isLigand[2] == 0 && b.aatype[2] == 22);
  }
  // 3. RF3 ligand aatype: non-polymer ligand gets UNK(20), standard-residue ligand keeps its residue type.
  {
    Component lig = parseCcdComponent(
        "data_LGR\n_chem_comp.id LGR\n_chem_comp.type NON-POLYMER\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "C1 C 0 0 0 0\n");
    Component ala = parseCcdComponent(
        "data_ALA\n_chem_comp.id ALA\n_chem_comp.type 'L-PEPTIDE LINKING'\n_chem_comp.one_letter_code A\n"
        "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
        "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
        "N N 0 0 0 0\nCA C 0 1 0 0\n");
    FeaturiseOptions o;
    o.atomizedUnknownRestype = 2;
    o.atomizeLigandBonded = true;
    o.ligands = {lig, ala};
    Batch b = featuriseProtein("AA", o);
    assert(b.tokens == 5);
    assert(b.aatype[2] == 20);           // non-polymer -> UNK
    assert(b.aatype[3] == 0 && b.aatype[4] == 0); // ALA ligand -> ALA(0)
  }
  // 4. BioEmu2 rejects cyclic chains and non-empty templates, and allows+skips metalc bonds.
  {
    bool threw = false;
    try {
      bioemu2::jobFromAf3Json(parseJson(
          R"({"name":"c","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACG","cyclic":true}}]})"));
    } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    threw = false;
    try {
      bioemu2::jobFromAf3Json(parseJson(
          R"({"name":"t","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACG","templates":[{"mmcif":"data_x\n"}]}}]})"));
    } catch (const std::runtime_error&) { threw = true; }
    assert(threw);

    bioemu2::Job mj = bioemu2::jobFromAf3Json(parseJson(R"({
      "name":"m","modelSeeds":[1],
      "sequences":[{"protein":{"id":"A","sequence":"ACG"}},{"ligand":{"id":"Z","ccdCodes":["ZN"]}}],
      "bondedAtomPairs":[[["A",2,"SG"],["Z",1,"ZN"]]],
      "bondedAtomTypes":["metalc"],
      "userCCD":"data_ZN\n_chem_comp.id ZN\n_chem_comp.type NON-POLYMER\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nZN ZN\n"
    })"));
    assert(mj.bonds.empty());
  }
  std::cout << "Fix 10 (ligandAllLeavingWhenBonded, DNA/RNA freeResidue, RF3 ligand aatype, BioEmu2 guards) passed\n";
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
  testFix1MseMatrix();
  testFix2DedupUnpairedMsa();
  testFix3Af3UserCcdParentLookup();
  testFix4Boltz2WideTokensSafety();
  testFix5Rf3SymIdLexSort();
  testFix6MetalcBonds();
  testFix7TemplatePolicy();
  testFix8ChainSorting();
  testFix9Boltz2ConstraintSafety();
  testFix10FinalParityChecks();
  std::cout << "All 20 Round-2 parity and safety regressions passed.\n";
  return 0;
}
