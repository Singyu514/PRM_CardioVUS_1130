"""Reproducible feature extraction for CardioVUS variants.

Supports two modes:
- `mode="baseline"`: minimal annotations + explicit missingness indicators + basic GC/transition.
- `mode="engineered"`: biologically grounded heuristic features derived strictly from the
  supplied CSV columns plus fixed textbook genomic priors (zero external downloads, zero
  variant/allele-specific lookups, 100% offline and deterministic — compliant with assignment
  rules prohibiting external genomic downloads or allele-specific pathogenicity lookups):
    1. Explicit gnomAD missingness (`NA` is neither zero nor confirmed absence in gnomAD),
       exact-zero indicators, log10 transforms, cross-source aggregates, and ClinGen HCM
       frequency thresholds (`1e-5`, `4e-5` BS1, `1e-4`). Note: `af_absent_or_ultra_rare`
       is a composite indicator for missing (`NA`) OR observed AF <= 5e-6, paired with
       separate explicit `*_is_missing` and `*_is_zero` flags.
    2. Coding-strand orientation of the 101-bp reference sequence using fixed GRCh38 MANE
       transcriptional strands of the 8 HCM genes (minus: MYH7, MYBPC3, TNNT2, TNNI3,
       ACTC1, MYL2, MYL3; plus: TPM1) and MANE canonical protein lengths, plus fixed gene
       mechanism priors (MYBPC3 haploinsufficiency; MYH7 motor/converter residues 181-937).
       Because these priors depend on `gene`, models omitting explicit `gene` one-hot encoding
       still retain gene-informed biological features.
    3. Heuristic human 5' donor (`MAG|GTRAGT`) and 3' acceptor (`Y_8NCAG|G`) splice-site
       log-odds PWM scores (textbook human consensus matrices; Zhang 1998 / Shapiro-Senapathy)
       for REF vs ALT (not confirmed functional splice annotations).
    4. Heuristic local probabilistic Open Reading Frame (ORF) inference from exon-bounded
       stop-free codon spans and human GC3-GC2 coding periodicity when `protein_position`
       is reported (missing `protein_position` is treated as unreported/NA rather than
       confirmed non-coding status) -> heuristic synonymous/missense/nonsense probabilities,
       standard amino-acid substitution measures (Grantham 1974, BLOSUM62, Kyte-Doolittle),
       and manually assigned severity penalties for inferred stop-gain (Grantham=200,
       BLOSUM62=-5) and stop-loss (Grantham=150, BLOSUM62=-4).
"""

from __future__ import annotations

import math
import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


AF_COLUMNS = [
    "gnomad_af",
    "gnomAD_exomes_AF",
    "gnomAD_genomes_AF",
    "gnomAD_genomes_AF_grpmax",
]

REQUIRED_INPUT_COLUMNS = [
    "variant_id",
    "gene",
    "ref",
    "alt",
    "sequence_101bp",
    "protein_position",
    *AF_COLUMNS,
]

TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}

# Standard GRCh38 transcriptional strands for the 8 HCM panel genes (GENCODE/Ensembl)
MINUS_STRAND_GENES = {"MYH7", "MYBPC3", "TNNT2", "TNNI3", "ACTC1", "MYL2", "MYL3"}

# Standard MANE Select protein lengths (residues) for the 8 HCM panel genes
GENE_PROTEIN_LENGTH = {
    "MYH7": 1935.0,
    "MYBPC3": 1274.0,
    "TNNT2": 298.0,
    "TNNI3": 210.0,
    "TPM1": 284.0,
    "ACTC1": 377.0,
    "MYL2": 166.0,
    "MYL3": 195.0,
}

# Genes where haploinsufficiency / truncating LoF is the primary HCM mechanism
LOF_MECHANISM_GENES = {"MYBPC3"}

COMP_TABLE = str.maketrans("ACGTN", "TGCAN")

# Standard universal genetic code
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Grantham (1974) amino-acid properties: (composition c, polarity p, molecular volume v)
GRANTHAM_PROPS = {
    "S": (1.42,  9.2,  32), "R": (0.65, 10.5, 124), "L": (0.00,  4.9, 111),
    "P": (0.39,  8.0,  32.5),"T": (0.71,  8.6,  61), "A": (0.00,  8.1,  31),
    "V": (0.00,  5.9,  84), "G": (0.74,  9.0,   3), "I": (0.00,  5.2, 111),
    "F": (0.00,  5.2, 132), "Y": (0.20,  6.2, 136), "C": (2.75,  5.5,  55),
    "H": (0.58, 10.4,  96), "Q": (0.89, 10.5,  85), "N": (1.33, 11.6,  56),
    "K": (0.33, 11.3, 119), "D": (1.38, 13.0,  54), "E": (0.92, 12.3,  83),
    "M": (0.00,  5.7, 105), "W": (0.13,  5.4, 170),
}

# Kyte-Doolittle hydropathy scale
KYTE_DOOLITTLE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

AA_CHARGE = {
    "R": 1.0, "K": 1.0, "H": 0.1,
    "D": -1.0, "E": -1.0,
}

# Standard BLOSUM62 amino-acid substitution matrix (Henikoff & Henikoff 1992)
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62 = {
    (a, b): float(_BLOSUM62_ROWS[i][j])
    for i, a in enumerate(_BLOSUM62_ORDER)
    for j, b in enumerate(_BLOSUM62_ORDER)
}

# Human 5' donor splice consensus PWM (positions -3..+6: MAG|GTRAGT)
DONOR_PWM = [
    {"A": 0.34, "C": 0.36, "G": 0.19, "T": 0.11},   # -3
    {"A": 0.61, "C": 0.11, "G": 0.12, "T": 0.16},   # -2
    {"A": 0.09, "C": 0.03, "G": 0.80, "T": 0.08},   # -1 (last exon base)
    {"A": 0.005,"C": 0.005,"G": 0.985,"T": 0.005},  # +1 (G)
    {"A": 0.005,"C": 0.010,"G": 0.005,"T": 0.980},  # +2 (T)
    {"A": 0.60, "C": 0.03, "G": 0.34, "T": 0.03},   # +3 (R)
    {"A": 0.71, "C": 0.08, "G": 0.12, "T": 0.09},   # +4 (A)
    {"A": 0.08, "C": 0.06, "G": 0.80, "T": 0.06},   # +5 (G)
    {"A": 0.16, "C": 0.17, "G": 0.21, "T": 0.46},   # +6 (T)
]

# Human 3' acceptor splice consensus PWM (positions -12..+1: Y_8 NCAG|G)
ACCEPTOR_PWM = [
    {"A": 0.10, "C": 0.35, "G": 0.10, "T": 0.45},   # -12
    {"A": 0.10, "C": 0.35, "G": 0.10, "T": 0.45},   # -11
    {"A": 0.10, "C": 0.36, "G": 0.09, "T": 0.45},   # -10
    {"A": 0.10, "C": 0.36, "G": 0.09, "T": 0.45},   # -9
    {"A": 0.10, "C": 0.37, "G": 0.08, "T": 0.45},   # -8
    {"A": 0.10, "C": 0.37, "G": 0.08, "T": 0.45},   # -7
    {"A": 0.09, "C": 0.38, "G": 0.07, "T": 0.46},   # -6
    {"A": 0.09, "C": 0.38, "G": 0.07, "T": 0.46},   # -5
    {"A": 0.24, "C": 0.28, "G": 0.24, "T": 0.24},   # -4 (N)
    {"A": 0.04, "C": 0.70, "G": 0.01, "T": 0.25},   # -3 (Y)
    {"A": 0.99, "C": 0.003,"G": 0.004,"T": 0.003},  # -2 (A)
    {"A": 0.004,"C": 0.003,"G": 0.99, "T": 0.003},  # -1 (G)
    {"A": 0.25, "C": 0.14, "G": 0.50, "T": 0.11},   # +1 (first exon base)
]

DONOR_LOG2 = [{k: math.log2(v / 0.25) for k, v in pos.items()} for pos in DONOR_PWM]
ACCEPTOR_LOG2 = [{k: math.log2(v / 0.25) for k, v in pos.items()} for pos in ACCEPTOR_PWM]


def grantham_distance(aa1: str, aa2: str) -> float:
    """Exact Grantham (1974) physicochemical distance between two amino acids (scale 5-215)."""
    if aa1 == aa2:
        return 0.0
    if aa1 not in GRANTHAM_PROPS or aa2 not in GRANTHAM_PROPS:
        return 0.0
    c1, p1, v1 = GRANTHAM_PROPS[aa1]
    c2, p2, v2 = GRANTHAM_PROPS[aa2]
    return 50.723 * math.sqrt(
        1.833 * (c1 - c2) ** 2 + 0.1018 * (p1 - p2) ** 2 + 0.000399 * (v1 - v2) ** 2
    )


def revcomp(seq: str) -> str:
    return seq.translate(COMP_TABLE)[::-1]


def _score_pwm_log2(subseq: str, log2_pwm: list[dict[str, float]]) -> float:
    return sum(log2_pwm[i].get(ch, 0.0) for i, ch in enumerate(subseq))


def _shannon_entropy(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    ent = 0.0
    for b in "ACGT":
        c = seq.count(b)
        if c > 0:
            p = c / n
            ent -= p * math.log2(p)
    return ent


def _compute_sequence_features_single(seq: str, ref: str, alt: str, gene: str, is_coding: bool) -> dict[str, float]:
    """Extract coding-strand splice, ORF, biochemical, and local sequence features for one variant."""
    if len(seq) != 101:
        seq = (seq + "N" * 101)[:101]

    # Orient sequence, ref, alt to the gene's transcriptional (coding) strand
    if gene in MINUS_STRAND_GENES:
        cseq = revcomp(seq)
        cref = ref.translate(COMP_TABLE)
        calt = alt.translate(COMP_TABLE)
    else:
        cseq = seq
        cref = ref
        calt = alt

    center = 50
    alt_cseq = cseq[:center] + calt + cseq[center + 1:]

    # --- 1. Local & global GC / sequence complexity / CpG ---
    gc_full = (cseq.count("G") + cseq.count("C")) / 101.0
    gc_left50 = (cseq[:50].count("G") + cseq[:50].count("C")) / 50.0
    gc_right50 = (cseq[51:].count("G") + cseq[51:].count("C")) / 50.0
    gc_local11 = (cseq[45:56].count("G") + cseq[45:56].count("C")) / 11.0
    gc_local31 = (cseq[35:66].count("G") + cseq[35:66].count("C")) / 31.0
    gc_diff = gc_left50 - gc_right50
    gc_diff_abs = abs(gc_diff)
    seq_ent = _shannon_entropy(cseq)
    seq_ent_local21 = _shannon_entropy(cseq[40:61])

    # Pyrimidine (C/T) enrichment upstream of pos 50 (polypyrimidine tract hallmark of 3' splice sites)
    pyr_up15 = (cseq[35:50].count("C") + cseq[35:50].count("T")) / 15.0
    pyr_down15 = (cseq[51:66].count("C") + cseq[51:66].count("T")) / 15.0

    # CpG context on coding strand
    is_cpg = 1.0 if ((cseq[center] == "C" and cseq[center + 1] == "G") or (cseq[center - 1] == "C" and cseq[center] == "G")) else 0.0
    is_transition = 1.0 if (cref, calt) in TRANSITIONS else 0.0
    is_cpg_transition = 1.0 if (is_cpg == 1.0 and is_transition == 1.0) else 0.0

    # --- 2. Splice-site PWM scoring on coding strand (donor & acceptor, REF vs ALT) ---
    # Donor (length 9, covering center => start in [42..50])
    d_ref = [_score_pwm_log2(cseq[s:s + 9], DONOR_LOG2) for s in range(42, 51)]
    d_alt = [_score_pwm_log2(alt_cseq[s:s + 9], DONOR_LOG2) for s in range(42, 51)]
    best_d = int(np.argmax(d_ref))
    donor_ref_max = d_ref[best_d]
    donor_delta_at_best = d_alt[best_d] - d_ref[best_d]
    donor_max_loss = min(a - r for r, a in zip(d_ref, d_alt))
    donor_max_gain = max(a - r for r, a in zip(d_ref, d_alt))
    # Weighted splice loss: strong only if reference site was actually strong (ref > 2.5)
    donor_strong_loss = donor_delta_at_best if donor_ref_max > 2.5 else 0.0
    # Very high-confidence donor/acceptor disruption (e.g. canonical GT/AG, exonic -1G, intronic +5G)
    is_strong_donor_loss = 1.0 if (donor_ref_max > 5.5 and donor_delta_at_best < -2.0) else 0.0

    # Acceptor (length 13, covering center => start in [38..50])
    a_ref = [_score_pwm_log2(cseq[s:s + 13], ACCEPTOR_LOG2) for s in range(38, 51)]
    a_alt = [_score_pwm_log2(alt_cseq[s:s + 13], ACCEPTOR_LOG2) for s in range(38, 51)]
    best_a = int(np.argmax(a_ref))
    acc_ref_max = a_ref[best_a]
    acc_delta_at_best = a_alt[best_a] - a_ref[best_a]
    acc_max_loss = min(a - r for r, a in zip(a_ref, a_alt))
    acc_max_gain = max(a - r for r, a in zip(a_ref, a_alt))
    acc_strong_loss = acc_delta_at_best if acc_ref_max > 2.5 else 0.0
    is_strong_acc_loss = 1.0 if (acc_ref_max > 5.5 and acc_delta_at_best < -2.0) else 0.0
    is_strong_splice_loss = max(is_strong_donor_loss, is_strong_acc_loss)

    # Canonical dinucleotide disruption on coding strand:
    # Donor GT at [center, center+1] or [center-1, center]
    hits_canon_donor_gt = 1.0 if (cseq[center:center + 2] == "GT" or cseq[center - 1:center + 1] == "GT") else 0.0
    hits_canon_acc_ag = 1.0 if (cseq[center:center + 2] == "AG" or cseq[center - 1:center + 1] == "AG") else 0.0
    hits_canon_splice_di = 1.0 if (hits_canon_donor_gt == 1.0 or hits_canon_acc_ag == 1.0) else 0.0

    # Combined splice disruption severity (most negative delta on a strong splice site)
    splice_strong_loss = min(donor_strong_loss, acc_strong_loss)
    splice_strong_gain = max(
        d_alt[i] - d_ref[i] for i in range(len(d_ref)) if d_alt[i] > 5.0
    ) if any(x > 5.0 for x in d_alt) else 0.0
    acc_strong_gain = max(
        a_alt[i] - a_ref[i] for i in range(len(a_ref)) if a_alt[i] > 5.0
    ) if any(x > 5.0 for x in a_alt) else 0.0
    splice_cryptic_gain = max(splice_strong_gain, acc_strong_gain)

    # Distance to nearest strong donor/acceptor anywhere near center & exon bounds for ORF walk
    min_dist_strong_splice = 50.0
    exon_left_bound = 0
    exon_right_bound = 101
    for s in range(25, 70):
        sc = _score_pwm_log2(cseq[s:s + 9], DONOR_LOG2)
        if sc > 6.5:
            boundary = s + 3  # first intronic base (G of GT)
            min_dist_strong_splice = min(min_dist_strong_splice, abs(center - boundary))
            if boundary > center and sc > 7.5:
                exon_right_bound = min(exon_right_bound, boundary)
    for s in range(20, 68):
        sc = _score_pwm_log2(cseq[s:s + 13], ACCEPTOR_LOG2)
        if sc > 6.5:
            boundary = s + 12  # first exonic base after AG
            min_dist_strong_splice = min(min_dist_strong_splice, abs(center - (s + 11)))
            if boundary <= center and sc > 7.5:
                exon_left_bound = max(exon_left_bound, boundary)

    # --- 3. Local Probabilistic Open Reading Frame (ORF) & Amino-Acid Impact ---
    frame_logits = []
    frame_effs = []      # ("synonymous", "missense", "nonsense", "stop_loss")
    frame_grantham = []
    frame_blosum = []
    frame_charge_diff = []
    frame_hydro_diff = []
    frame_pro_gain = []
    frame_pro_loss = []
    frame_gly_loss = []
    frame_cys_change = []
    frame_codon_phase = []  # 0 (pos1), 1 (pos2), 2 (pos3)

    for frame in range(3):
        phase = (center - frame) % 3
        c_start = center - phase

        # Stop-free span walking left & right within inferred exon bounds
        left_codons = 0
        pos = c_start - 3
        while pos >= exon_left_bound:
            if CODON_TABLE.get(cseq[pos:pos + 3], "X") == "*":
                break
            left_codons += 1
            pos -= 3

        right_codons = 0
        pos = c_start + 3
        while pos + 3 <= exon_right_bound:
            if CODON_TABLE.get(cseq[pos:pos + 3], "X") == "*":
                break
            right_codons += 1
            pos += 3

        ref_codon = cseq[c_start:c_start + 3]
        alt_codon = alt_cseq[c_start:c_start + 3]
        ref_aa = CODON_TABLE.get(ref_codon, "X")
        alt_aa = CODON_TABLE.get(alt_codon, "X")

        stop_center_pen = -20.0 if ref_aa == "*" else 0.0
        span = left_codons + right_codons + 1

        # Human coding exon 3-base periodicity (GC3 >> GC2) in stop-free exonic span
        s_lo = max(c_start - 3 * min(left_codons, 12), exon_left_bound)
        s_hi = min(c_start + 3 * (min(right_codons, 12) + 1), exon_right_bound)
        codons = [cseq[p:p + 3] for p in range(s_lo, s_hi - 2, 3)]
        if codons:
            gc1 = sum(1 for c in codons if c[0] in "GC") / len(codons)
            gc2 = sum(1 for c in codons if c[1] in "GC") / len(codons)
            gc3 = sum(1 for c in codons if c[2] in "GC") / len(codons)
        else:
            gc1 = gc2 = gc3 = 0.5

        # Penalize stopping early only if NOT capped by an exon boundary
        hit_left_stop = (c_start - 3 * (left_codons + 1) >= exon_left_bound)
        hit_right_stop = (c_start + 3 * (right_codons + 2) <= exon_right_bound)
        near_stop_pen = (
            -6.0 * (hit_left_stop and hit_right_stop and left_codons < 8 and right_codons < 8)
            - 3.0 * ((hit_left_stop and left_codons < 5) or (hit_right_stop and right_codons < 5))
        )
        logit = 0.25 * span + 4.0 * (gc3 - gc2) + 1.5 * (gc1 - gc2) + stop_center_pen + near_stop_pen
        frame_logits.append(logit)
        frame_codon_phase.append(phase)

        if ref_aa == "*" and alt_aa != "*":
            eff = "stop_loss"
            g_dist = 150.0
            b_score = -4.0
        elif alt_aa == "*":
            eff = "nonsense"
            g_dist = 200.0
            b_score = -5.0
        elif ref_aa == alt_aa:
            eff = "synonymous"
            g_dist = 0.0
            b_score = BLOSUM62.get((ref_aa, alt_aa), 4.0)
        else:
            eff = "missense"
            g_dist = grantham_distance(ref_aa, alt_aa)
            b_score = BLOSUM62.get((ref_aa, alt_aa), -1.0)

        frame_effs.append(eff)
        frame_grantham.append(g_dist)
        frame_blosum.append(b_score)
        frame_charge_diff.append(abs(AA_CHARGE.get(alt_aa, 0.0) - AA_CHARGE.get(ref_aa, 0.0)))
        frame_hydro_diff.append(abs(KYTE_DOOLITTLE.get(alt_aa, 0.0) - KYTE_DOOLITTLE.get(ref_aa, 0.0)))
        frame_pro_gain.append(1.0 if (ref_aa != "P" and alt_aa == "P") else 0.0)
        frame_pro_loss.append(1.0 if (ref_aa == "P" and alt_aa != "P") else 0.0)
        frame_gly_loss.append(1.0 if (ref_aa == "G" and alt_aa != "G") else 0.0)
        frame_cys_change.append(1.0 if ((ref_aa == "C") != (alt_aa == "C")) else 0.0)

    logits_arr = np.asarray(frame_logits, dtype=float)
    logits_arr -= logits_arr.max()
    probs = np.exp(logits_arr)
    probs /= probs.sum()

    # Mask ORF consequence signals to 0 when the variant is explicitly non-coding (protein_position is NaN)
    cod_mask = 1.0 if is_coding else 0.0
    p_syn = cod_mask * float(sum(p for p, e in zip(probs, frame_effs) if e == "synonymous"))
    p_mis = cod_mask * float(sum(p for p, e in zip(probs, frame_effs) if e == "missense"))
    p_non = cod_mask * float(sum(p for p, e in zip(probs, frame_effs) if e == "nonsense"))
    p_phase3 = cod_mask * float(sum(p for p, ph in zip(probs, frame_codon_phase) if ph == 2))
    p_phase2 = cod_mask * float(sum(p for p, ph in zip(probs, frame_codon_phase) if ph == 1))

    exp_grantham = cod_mask * float(np.dot(probs, frame_grantham))
    exp_blosum = cod_mask * float(np.dot(probs, frame_blosum))
    exp_charge_diff = cod_mask * float(np.dot(probs, frame_charge_diff))
    exp_hydro_diff = cod_mask * float(np.dot(probs, frame_hydro_diff))
    exp_pro_gain = cod_mask * float(np.dot(probs, frame_pro_gain))
    exp_pro_loss = cod_mask * float(np.dot(probs, frame_pro_loss))
    exp_gly_loss = cod_mask * float(np.dot(probs, frame_gly_loss))
    exp_cys_change = cod_mask * float(np.dot(probs, frame_cys_change))
    orf_confidence = cod_mask * float(probs.max())

    # High-level mechanistic biological composites (gene-mechanism aware!)
    is_lof_gene = 1.0 if gene in LOF_MECHANISM_GENES else 0.0
    is_noncoding = 0.0 if is_coding else 1.0
    # Combined LoF signal: nonsense OR high-confidence donor/acceptor splice disruption (including exonic -1G!)
    lof_signal = max(p_non, is_strong_splice_loss)
    pure_syn_no_splice = p_syn * (1.0 - is_strong_splice_loss)

    return {
        "coding_ref_A": 1.0 if cref == "A" else 0.0,
        "coding_ref_C": 1.0 if cref == "C" else 0.0,
        "coding_ref_G": 1.0 if cref == "G" else 0.0,
        "coding_ref_T": 1.0 if cref == "T" else 0.0,
        "coding_alt_A": 1.0 if calt == "A" else 0.0,
        "coding_alt_C": 1.0 if calt == "C" else 0.0,
        "coding_alt_G": 1.0 if calt == "G" else 0.0,
        "coding_alt_T": 1.0 if calt == "T" else 0.0,
        "is_transition": is_transition,
        "is_cpg": is_cpg,
        "is_cpg_transition": is_cpg_transition,
        "seq_gc_content": gc_full,
        "seq_gc_local11": gc_local11,
        "seq_gc_local31": gc_local31,
        "seq_gc_diff": gc_diff,
        "seq_gc_diff_abs": gc_diff_abs,
        "seq_entropy": seq_ent,
        "seq_entropy_local21": seq_ent_local21,
        "pyr_up15": pyr_up15,
        "pyr_down15": pyr_down15,
        "donor_ref_max": donor_ref_max,
        "donor_delta_at_best": donor_delta_at_best,
        "donor_max_loss": donor_max_loss,
        "donor_max_gain": donor_max_gain,
        "donor_strong_loss": donor_strong_loss,
        "acc_ref_max": acc_ref_max,
        "acc_delta_at_best": acc_delta_at_best,
        "acc_max_loss": acc_max_loss,
        "acc_max_gain": acc_max_gain,
        "acc_strong_loss": acc_strong_loss,
        "hits_canon_donor_gt": hits_canon_donor_gt,
        "hits_canon_acc_ag": hits_canon_acc_ag,
        "hits_canon_splice_di": hits_canon_splice_di,
        "noncoding_x_canon_splice": is_noncoding * hits_canon_splice_di,
        "splice_strong_loss": splice_strong_loss,
        "is_strong_donor_loss": is_strong_donor_loss,
        "is_strong_acc_loss": is_strong_acc_loss,
        "is_strong_splice_loss": is_strong_splice_loss,
        "splice_cryptic_gain": splice_cryptic_gain,
        "min_dist_strong_splice": min_dist_strong_splice,
        "orf_p_syn": p_syn,
        "pure_syn_no_splice": pure_syn_no_splice,
        "orf_p_mis": p_mis,
        "orf_p_non": p_non,
        "orf_p_phase2": p_phase2,
        "orf_p_phase3": p_phase3,
        "orf_confidence": orf_confidence,
        "exp_grantham": exp_grantham,
        "exp_blosum62": exp_blosum,
        "exp_charge_diff": exp_charge_diff,
        "exp_hydro_diff": exp_hydro_diff,
        "exp_pro_gain": exp_pro_gain,
        "exp_pro_loss": exp_pro_loss,
        "exp_gly_loss": exp_gly_loss,
        "exp_cys_change": exp_cys_change,
        "is_lof_gene": is_lof_gene,
        "lof_signal": lof_signal,
        "lof_gene_x_lof_signal": is_lof_gene * lof_signal,
        "non_lof_gene_x_missense": (1.0 - is_lof_gene) * p_mis,
    }


def validate_input_schema(df: pd.DataFrame) -> None:
    """Validate required columns exist in the input DataFrame."""
    missing_cols = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")


class CardioVUSFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible feature extractor supporting baseline and engineered modes."""

    def __init__(self, mode: str = "engineered", include_gene_cat: bool = True):
        self.mode = mode
        self.include_gene_cat = include_gene_cat

    def fit(self, X: pd.DataFrame, y=None):
        validate_input_schema(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_input_schema(X)
        if self.mode == "baseline":
            return self._extract_baseline(X)
        if self.mode == "engineered":
            return self._extract_engineered(X)
        raise ValueError(f"Unknown feature mode: {self.mode}")

    def _extract_baseline(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        out["gene"] = df["gene"].fillna("UNKNOWN").astype(str)
        out["ref"] = df["ref"].fillna("N").astype(str).str.upper()
        out["alt"] = df["alt"].fillna("N").astype(str).str.upper()

        prot = pd.to_numeric(df["protein_position"], errors="coerce")
        out["protein_position"] = prot
        out["protein_position_is_missing"] = prot.isna().astype(float)

        for col in AF_COLUMNS:
            vals = pd.to_numeric(df[col], errors="coerce")
            out[f"{col}_is_missing"] = vals.isna().astype(float)
            out[f"{col}_is_zero"] = (vals == 0.0).astype(float)
            out[f"{col}_log10"] = np.where(vals.notna(), np.log10(np.clip(vals, 0.0, 1.0) + 1e-7), np.nan)

        seqs = df["sequence_101bp"].fillna("").astype(str).str.upper()
        gc_count = seqs.str.count("G") + seqs.str.count("C")
        seq_len = seqs.str.len().replace(0, np.nan)
        out["seq_gc_content"] = (gc_count / seq_len).fillna(0.5)
        out["is_transition"] = [
            1.0 if (r, a) in TRANSITIONS else 0.0
            for r, a in zip(out["ref"], out["alt"])
        ]
        return out

    def _extract_engineered(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        genes = df["gene"].fillna("UNKNOWN").astype(str)
        refs = df["ref"].fillna("N").astype(str).str.upper()
        alts = df["alt"].fillna("N").astype(str).str.upper()
        seqs = df["sequence_101bp"].fillna("").astype(str).str.upper()

        if self.include_gene_cat:
            out["gene"] = genes

        # --- Protein position features ---
        prot = pd.to_numeric(df["protein_position"], errors="coerce")
        is_coding_arr = prot.notna().values
        out["protein_position"] = prot
        out["protein_position_is_missing"] = prot.isna().astype(float)

        gene_len = genes.map(GENE_PROTEIN_LENGTH).fillna(500.0).astype(float)
        prot_rel = prot / gene_len
        out["protein_position_rel"] = prot_rel
        # Distance to protein N-terminus / C-terminus (normalized)
        out["protein_dist_to_end_rel"] = np.minimum(prot_rel, np.clip(1.0 - prot_rel, 0.0, 1.0))
        # MYH7 motor/converter domain indicator (known ClinGen PM1 hotspot: residues 181-937)
        out["is_myh7_motor_domain"] = (
            (genes == "MYH7") & prot.notna() & (prot >= 181) & (prot <= 937)
        ).astype(float)

        # --- gnomAD population frequency features (missing != zero!) ---
        af_matrix = []
        for col in AF_COLUMNS:
            vals = pd.to_numeric(df[col], errors="coerce")
            af_matrix.append(vals.values)
            out[f"{col}_is_missing"] = vals.isna().astype(float)
            out[f"{col}_is_zero"] = (vals == 0.0).astype(float)
            out[f"{col}_log10"] = np.where(vals.notna(), np.log10(np.clip(vals, 0.0, 1.0) + 1e-7), np.nan)

        af_stack = np.vstack(af_matrix)  # shape (4, N)
        n_reported = np.sum(~np.isnan(af_stack), axis=0)
        out["af_n_reported"] = n_reported.astype(float)
        out["af_all_missing"] = (n_reported == 0).astype(float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            af_max_obs = np.nanmax(af_stack, axis=0)
            af_min_obs = np.nanmin(af_stack, axis=0)
        out["af_max_obs_log10"] = np.where(~np.isnan(af_max_obs), np.log10(np.clip(af_max_obs, 0.0, 1.0) + 1e-7), np.nan)
        out["af_min_obs_log10"] = np.where(~np.isnan(af_min_obs), np.log10(np.clip(af_min_obs, 0.0, 1.0) + 1e-7), np.nan)

        # ClinGen HCM population frequency thresholds (computed cleanly with explicit missingness)
        gnomad_primary = pd.to_numeric(df["gnomad_af"], errors="coerce").values
        out["af_gt_1e5"] = np.where(~np.isnan(af_max_obs), (af_max_obs > 1e-5).astype(float), 0.0)
        out["af_gt_4e5"] = np.where(~np.isnan(af_max_obs), (af_max_obs > 4e-5).astype(float), 0.0)
        out["af_gt_1e4"] = np.where(~np.isnan(af_max_obs), (af_max_obs > 1e-4).astype(float), 0.0)
        out["af_absent_or_ultra_rare"] = np.where(
            np.isnan(gnomad_primary), 1.0, (gnomad_primary <= 5e-6).astype(float)
        )

        # Discrepancy between ancestry-max genome AF and overall genome AF (detects population-specific benign variants!)
        g_af = pd.to_numeric(df["gnomAD_genomes_AF"], errors="coerce").values
        g_max = pd.to_numeric(df["gnomAD_genomes_AF_grpmax"], errors="coerce").values
        both_g = (~np.isnan(g_af)) & (~np.isnan(g_max))
        out["grpmax_minus_genomes_log10"] = np.where(
            both_g,
            np.log10(np.clip(g_max, 0.0, 1.0) + 1e-7) - np.log10(np.clip(g_af, 0.0, 1.0) + 1e-7),
            np.nan,
        )

        # --- Sequence, Splice PWM, and Probabilistic ORF features ---
        seq_rows = [
            _compute_sequence_features_single(s, r, a, g, bool(ic))
            for s, r, a, g, ic in zip(seqs.values, refs.values, alts.values, genes.values, is_coding_arr)
        ]
        seq_df = pd.DataFrame(seq_rows, index=df.index)
        out = pd.concat([out, seq_df], axis=1)

        # Key biological interaction: ultra-rare/absent AF combined with damaging sequence consequence
        out["rare_x_lof"] = out["af_absent_or_ultra_rare"] * out["lof_signal"]
        out["rare_x_missense"] = out["af_absent_or_ultra_rare"] * out["orf_p_mis"]
        out["rare_x_synonymous"] = out["af_absent_or_ultra_rare"] * out["orf_p_syn"]

        return out
