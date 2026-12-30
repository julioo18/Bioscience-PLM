"""Catalogue of the archived studies. Paths are relative to the project root.

Keep the original TEM-1 paths so all archived input checksums remain usable.
A study identifies one experimental readout, not just a protein.
"""
from dataclasses import dataclass
from pathlib import Path

ARCHIVE = Path("data/raw/proteingym_substitutions.zip")
CHECKPOINT = "facebook/esm2_t30_150M_UR50D"
REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"
ALL_REPRESENTATIONS = (
    "emb_mut_pos",
    "mean_local_5",
    "mean_local_10",
    "mean_local_20",
    "mean_pooled",
    "emb_mut_pos_delta",
    "emb_mut_pos_delta_mean_pooled",
)


@dataclass(frozen=True)
class Study:
    assay_id: str
    label: str
    raw_dir: Path
    folds: Path
    features: Path
    zero_shot: Path
    supervised: Path
    supervised_runs: tuple[str, ...] = ("baseline",)
    archived_esmc: bool = False
    esm2_zero_shot_sizes: tuple[str, ...] = ("35m", "150m", "650m")
    krr_representations: tuple[str, ...] = ("emb_mut_pos_delta",)
    embedding_size: str = "150m"
    esmc_comparison_baseline: str | None = "650m"

    @property
    def member(self):
        return f"DMS_ProteinGym_substitutions/{self.assay_id}.csv"


def protein_study(
    protein: str,
    short_name: str,
    label: str,
    assay_id: str,
    *,
    feature_group: str | None = None,
    embedding_size: str = "150m",
    esm2_zero_shot_sizes: tuple[str, ...] = ("150m", "650m"),
    archived_esmc: bool = True,
    supervised_runs: tuple[str, ...] = ("baseline", "krr_rbf"),
    krr_representations: tuple[str, ...] = ("emb_mut_pos_delta",),
    esmc_comparison_baseline: str | None = "650m",
) -> Study:
    """Construct a Study with the standard multi-protein directory layout."""
    group = feature_group or short_name
    return Study(
        assay_id=assay_id,
        label=label,
        raw_dir=Path("data/raw") / protein / assay_id,
        folds=Path("data/processed") / protein / f"{assay_id}_folds.csv",
        features=Path(f"features/{protein}_{group}_esm2_{embedding_size}"),
        zero_shot=Path("results") / protein / "zero_shot" / short_name,
        supervised=Path("results") / protein / "supervised" / short_name,
        supervised_runs=supervised_runs,
        archived_esmc=archived_esmc,
        esm2_zero_shot_sizes=esm2_zero_shot_sizes,
        krr_representations=krr_representations,
        embedding_size=embedding_size,
        esmc_comparison_baseline=esmc_comparison_baseline,
    )


TEM1 = Study(
    "BLAT_ECOLX_Stiffler_2015", "TEM-1", Path("data/raw/tem1"),
    Path("data/processed/stiffler_single_folds.csv"), Path("features/esm2_150m"),
    Path("results/zero_shot"), Path("results/supervised"),
    supervised_runs=("baseline", "global_extension", "krr_rbf"), archived_esmc=True,
    esm2_zero_shot_sizes=("35m", "150m", "650m"),
    krr_representations=("emb_mut_pos_delta",),
    embedding_size="150m", esmc_comparison_baseline="650m",
)
# Aliases for the original unqualified commands. Other studies use explicit paths.
DEFAULT_STUDY = TEM1


def _p53(name, label, assay, group):
    return protein_study(
        "tp53",
        name,
        label,
        "P53_HUMAN_" + assay,
        feature_group=group,
        esm2_zero_shot_sizes=("35m", "150m", "650m"),
        archived_esmc=True,
        supervised_runs=("baseline", "krr_rbf"),
        krr_representations=ALL_REPRESENTATIONS,
        embedding_size="150m",
        esmc_comparison_baseline="650m",
    )


TP53 = (
    _p53("wt_nutlin", "WT Nutlin", "Giacomelli_2018_WT_Nutlin", "giacomelli_r72"),
    _p53("null_nutlin", "Null Nutlin", "Giacomelli_2018_Null_Nutlin", "giacomelli_r72"),
    _p53("null_etoposide", "Null Etoposide", "Giacomelli_2018_Null_Etoposide", "giacomelli_r72"),
    _p53("kotler_2018", "Kotler", "Kotler_2018", "kotler_p72"),
)

CALM1 = protein_study("calm1", "weile_2017", "Calmodulina", "CALM1_HUMAN_Weile_2017")
# The two assays have the same reference but only partially overlapping variant sets.
CYP2C9 = (
    protein_study("cyp2c9", "activity", "CYP2C9 attività", "CP2C9_HUMAN_Amorosi_2021_activity"),
    protein_study("cyp2c9", "abundance", "CYP2C9 abbondanza", "CP2C9_HUMAN_Amorosi_2021_abundance"),
)
SARS2_MPRO = protein_study("sars2_mpro", "flynn_2022", "SARS-CoV-2 Mpro", "R1AB_SARS2_Flynn_2022")
# Both Starr 2020 assays cover RBD sites 331-531 on the same 1,273-aa Spike reference (window 1-1022).
SARS2_SPIKE = (
    protein_study("sars2_spike", "binding", "Spike RBD binding", "SPIKE_SARS2_Starr_2020_binding"),
    protein_study("sars2_spike", "expression", "Spike RBD expression", "SPIKE_SARS2_Starr_2020_expression"),
)
INFA_HA = protein_study("infa_ha", "doud_2016", "Influenza A HA", "A0A2Z5U3Z0_9INFA_Doud_2016")
HIV1_REV = protein_study("hiv1_rev", "fernandes_2016", "HIV-1 Rev", "REV_HV1H2_Fernandes_2016")
DYR_ECOLI = protein_study("dyr_ecoli", "nguyen_2023", "E. coli DHFR", "DYR_ECOLI_Nguyen_2023")
RL40A_YEAST = protein_study("ubiquitin", "roscoe_2014", "Ubiquitina", "RL40A_YEAST_Roscoe_2014")
STUDIES = (TEM1, *TP53, CALM1, *CYP2C9, SARS2_MPRO, *SARS2_SPIKE, INFA_HA, HIV1_REV, DYR_ECOLI, RL40A_YEAST)
