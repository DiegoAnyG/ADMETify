/**
 * Curated human experimental RCSB PDB structures (and AlphaFold fallback for UGT1A1)
 * for all 35 ADMETify targets. Thumbnails load directly from official RCSB PDB CDN
 * with PDBe EBI PNG fallback — zero backend required.
 */

export const TARGET_PDB_CATALOG = {
  CYP3A4:   { name: "Cytochrome P450 3A4",                  uniprot: "P08684", pdbId: "5VCC", res: 1.70, method: "X-ray" },
  CYP2D6:   { name: "Cytochrome P450 2D6",                  uniprot: "P10635", pdbId: "3TBG", res: 2.10, method: "X-ray" },
  CYP2C9:   { name: "Cytochrome P450 2C9",                  uniprot: "P11712", pdbId: "1R9O", res: 2.00, method: "X-ray" },
  CYP1A2:   { name: "Cytochrome P450 1A2",                  uniprot: "P05177", pdbId: "2HI4", res: 1.95, method: "X-ray" },
  CYP2C19:  { name: "Cytochrome P450 2C19",                 uniprot: "P33261", pdbId: "4GQS", res: 2.87, method: "X-ray" },
  CYP2E1:   { name: "Cytochrome P450 2E1",                  uniprot: "P05181", pdbId: "3E6I", res: 2.20, method: "X-ray" },
  UGT1A1:   { name: "UDP-glucuronosyltransferase 1A1",      uniprot: "P22309", pdbId: null,   res: null, method: "AlphaFold" },
  AChE:     { name: "Acetylcholinesterase",                 uniprot: "P22303", pdbId: "4M0E", res: 2.00, method: "X-ray" },
  "COX-1":  { name: "Cyclooxygenase-1 (PTGS1)",             uniprot: "P23219", pdbId: "6Y3C", res: 3.36, method: "X-ray" },
  "COX-2":  { name: "Cyclooxygenase-2 (PTGS2)",             uniprot: "P35354", pdbId: "5F19", res: 2.04, method: "X-ray" },
  "MAO-A":  { name: "Monoamine oxidase A",                  uniprot: "P21397", pdbId: "2Z5Y", res: 2.17, method: "X-ray" },
  ACE:      { name: "Angiotensin-converting enzyme",        uniprot: "P12821", pdbId: "6H5W", res: 1.37, method: "X-ray" },
  hERG:     { name: "Potassium channel Kv11.1 (hERG)",      uniprot: "Q12809", pdbId: "7CN1", res: 3.20, method: "Cryo-EM" },
  BSEP:     { name: "Bile salt export pump (ABCB11)",       uniprot: "O95342", pdbId: "9EGE", res: 2.80, method: "Cryo-EM" },
  "P-gp":   { name: "P-glycoprotein (ABCB1)",               uniprot: "P08183", pdbId: "8Y6H", res: 2.49, method: "Cryo-EM" },
  BCRP:     { name: "Breast cancer resistance protein",     uniprot: "Q9UNQ0", pdbId: "8QCM", res: 2.39, method: "Cryo-EM" },
  MRP2:     { name: "Multidrug resistance protein 2",       uniprot: "Q92887", pdbId: "9C12", res: 2.75, method: "Cryo-EM" },
  "Cav1.2": { name: "L-type calcium channel Cav1.2",        uniprot: "Q13936", pdbId: "8WE6", res: 2.90, method: "Cryo-EM" },
  "Nav1.5": { name: "Cardiac sodium channel Nav1.5",        uniprot: "Q14524", pdbId: "7DTC", res: 3.20, method: "Cryo-EM" },
  "5-HT2B": { name: "Serotonin 5-HT2B receptor",            uniprot: "P41595", pdbId: "4IB4", res: 2.70, method: "X-ray" },
  "5-HT2A": { name: "Serotonin 5-HT2A receptor",            uniprot: "P28223", pdbId: "7WC8", res: 2.45, method: "X-ray" },
  ADRA1A:   { name: "Alpha-1A adrenergic receptor",         uniprot: "P35348", pdbId: "8THK", res: 2.60, method: "Cryo-EM" },
  ADRB1:    { name: "Beta-1 adrenergic receptor",           uniprot: "P08588", pdbId: "7BVQ", res: 2.50, method: "X-ray" },
  ADRB2:    { name: "Beta-2 adrenergic receptor",           uniprot: "P07550", pdbId: "1GQ4", res: 1.90, method: "X-ray" },
  PDE3A:    { name: "Phosphodiesterase 3A",                 uniprot: "Q14432", pdbId: "7L27", res: 1.70, method: "X-ray" },
  "nAChR-a7": { name: "Nicotinic ACh receptor alpha-7",     uniprot: "P36544", pdbId: "7KOO", res: 2.70, method: "Cryo-EM" },
  M1:       { name: "Muscarinic M1 receptor",               uniprot: "P11229", pdbId: "6ZFZ", res: 2.17, method: "X-ray" },
  M3:       { name: "Muscarinic M3 receptor",               uniprot: "P20309", pdbId: "8EA0", res: 2.56, method: "Cryo-EM" },
  H1:       { name: "Histamine H1 receptor",                uniprot: "P35367", pdbId: "8YN2", res: 2.66, method: "Cryo-EM" },
  D2:       { name: "Dopamine D2 receptor",                 uniprot: "P14416", pdbId: "5AER", res: 2.19, method: "X-ray" },
  MOR:      { name: "Mu-type opioid receptor",              uniprot: "P35372", pdbId: "8Y72", res: 2.65, method: "Cryo-EM" },
  SERT:     { name: "Serotonin transporter (SLC6A4)",       uniprot: "P31645", pdbId: "9HCO", res: 2.78, method: "Cryo-EM" },
  DAT:      { name: "Dopamine transporter (SLC6A3)",        uniprot: "Q01959", pdbId: "9EO4", res: 2.66, method: "Cryo-EM" },
  NET:      { name: "Norepinephrine transporter (SLC6A2)",  uniprot: "P23975", pdbId: "8ZP2", res: 2.40, method: "Cryo-EM" },
  "MAO-B":  { name: "Monoamine oxidase B",                  uniprot: "P27338", pdbId: "9FJT", res: 1.40, method: "X-ray" },
};

export function getPdbAssets(symbol) {
  const entry = TARGET_PDB_CATALOG[symbol];
  if (!entry) return null;
  if (!entry.pdbId) {
    return {
      ...entry,
      primaryImg: null,
      fallbackImg: null,
      externalUrl: `https://alphafold.ebi.ac.uk/entry/${entry.uniprot}`,
      badgeText: `AF-${entry.uniprot}`,
    };
  }
  const lower = entry.pdbId.toLowerCase();
  return {
    ...entry,
    primaryImg: `https://cdn.rcsb.org/images/structures/pdb/pdb_0000${lower}_assembly-1.jpeg`,
    fallbackImg: `https://www.ebi.ac.uk/pdbe/static/entry/${lower}_deposited_chain_front_image-800x800.png`,
    externalUrl: `https://www.rcsb.org/structure/${entry.pdbId}`,
    badgeText: `PDB ${entry.pdbId}`,
  };
}
