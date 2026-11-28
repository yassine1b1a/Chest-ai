# Cross-site generalisation plan for the lung-CT classifier

Status: research only, nothing trained. Pages were opened on 2026-11-28 via WebFetch/WebSearch; anything not opened or not stated on a page is marked **UNVERIFIED**. Arithmetic labelled "my calculation" is mine, not from a source.

## 0. Starting point and what it implies

| Observation (from the project) | Reading |
|---|---|
| Shipped CT model: in-dataset F1 0.99, external sens 0.20 / spec 0.93 / AUC 0.51 (IQ-OTH/NCCD, 300 slices) | Near-chance externally. 0.99 in-dataset on a ~1000-image set with no patient IDs is mostly slice leakage plus site shortcuts, not evidence of skill. Same failure pattern as [Zech 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764) (hospital identity detectable at 99.95%/99.98%) and [DeGrave 2021](https://news.cs.washington.edu/2021/06/01/allen-school-researchers-discover-medical-ai-models-rely-on-shortcuts-that-could-lead-to-misdiagnosis-of-covid-19-and-other-diseases) (source label used as shortcut). |
| DINOv2 frozen + logistic: AUC 0.80, sens 0.99, spec 0.20 | Ranking signal exists; the operating point is off. A threshold/prior shift is a different problem from a representation failure, and cheap to test (section 2.2). |
| BiomedCLIP frozen: AUC 0.60 | Weak. Do not assume "medical" pretraining beats general pretraining. |
| MedSigLIP untested | Worth one cheap run, but no published chest-CT evidence found (section 2.4). |

The central design rule, from DeGrave: **never let class be perfectly confounded with source.** Every source in training should contain both normal and malignant slices, or the model will learn the source.

## 1. Public data

### 1.1 Summary table

| Dataset | Size | Labels | Patient IDs | Format | Licence | Access | Role |
|---|---|---|---|---|---|---|---|
| [IQ-OTH/NCCD (Mendeley V4)](https://data.mendeley.com/datasets/bhmdr45bh2/4) | 110 cases, 1,190 slices (55 normal, 15 benign, 40 malignant) | normal / benign / malignant, no subtype | Not described on page (de-identified). Slice-to-case mapping **UNVERIFIED**; check filenames | Collected as DICOM; distributed as JPG slices (Kaggle mirror page returned 403, so the Kaggle packaging is **UNVERIFIED**) | CC BY 4.0 | Direct download, no approval | Primary external test set. Contains both classes from one site (good). |
| [Kaggle "Chest CT-Scan images" (what you already use)](https://huggingface.co/datasets/Kabil007/LungCancer4Types) | ~1,000 images (HF mirror: 613 train / 315 test / 72 val); IEEE DataPort entry says [867](https://ieee-dataport.org/comment/6138) (counts disagree) | adeno / large cell / normal / squamous | None | PNG/JPG | HF mirror says Apache-2.0; original Kaggle licence and origin **UNVERIFIED** | Direct | Training source only. Provenance unknown, so cannot be trusted as a "site". |
| [Lung-PET-CT-Dx (TCIA)](https://www.cancerimagingarchive.net/collection/lung-pet-ct-dx/) | 355 subjects, 436 studies, 251,135 images, ~127 GB; 5 radiologists drew tumour boxes | Subtype encoded in the patient ID letter: A adenocarcinoma, B small cell, E large cell, G squamous (per TCIA page). Another snippet says "C" for large cell, so **verify against the clinical XLSX before use** | Yes (e.g. Lung_Dx-A0251). One ID removed in v2 as a duplicate of another; 8 subjects removed in v5 | DICOM CT (+PET for 140); boxes as PASCAL VOC XML; clinical XLSX | CC BY 4.0 | TCIA NBIA Data Retriever manifest, or [IDC portal](https://portal.imaging.datacommons.cancer.gov/collections/lung_pet_ct_dx); no application | Best source of histology-confirmed subtypes with IDs. **No normals** (all cancer patients), and per-histology counts are not on the page (**UNVERIFIED**). Slice thickness 0.625 to 5 mm; single Chinese hospital group. |
| [LIDC-IDRI (TCIA)](https://www.cancerimagingarchive.net/collection/lidc-idri/) | 1,010 subjects (text says 1,018), ~133 GB | Nodule marks by 4 readers; diagnosis (benign / primary lung cancer / metastatic) only for a limited subset | Yes (LIDC-IDRI-0001 style); 8 patients have two timepoints | DICOM; XML annotations | CC BY 3.0 | TCIA manifest or IDC; no application | Heterogeneous multi-site scans. Not a normal-vs-cancer dataset: patients were screened with nodules, so "no nodule on this slice" is not "normal". Radiologist ratings are subjective; diagnosis labels cover few cases. Quirks: inconsistent rating systems in ~100 cases, bad XML values. |
| [LUNA16 (Zenodo)](https://zenodo.org/records/3723295) | Subset of LIDC-IDRI, 7 subsets of 6-7 GB (+ part 2/2), 47.7 GB for part 1 | Nodule coordinates and candidates only | Series UIDs | Converted volumes (MHD, not verified on page) | CC BY 4.0 (source LIDC is CC BY 3.0) | Zenodo, no approval | Same images as LIDC; no benefit as an extra independent source. Column meanings **UNVERIFIED** (page does not describe them). |
| [NSCLC-Radiogenomics (TCIA)](https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/) | 211 subjects, 286,754 images, ~98 GB | "NSCLC" only on the page; histology is in the clinical CSV (counts **UNVERIFIED**) | Yes | DICOM | CC BY 3.0 | TCIA / IDC | Cancer only, Stanford/Palo Alto VA. Extra positives, no normals. |
| [TCGA-LUAD](https://www.cancerimagingarchive.net/collection/tcga-luad/) | 69 subjects, 48,931 images, 19.6 GB | Adenocarcinoma only | Yes | DICOM | CC BY 3.0 | TCIA | Small, very heterogeneous scanners (useful as shift, bad as label source). Cancer only. |
| [TCGA-LUSC](https://www.cancerimagingarchive.net/collection/tcga-lusc/) | 37 subjects, 36,518 images, 15.0 GB | Squamous only | Yes | DICOM | CC BY 3.0 | TCIA | Same caveats. |
| [CPTAC-LUAD](https://www.cancerimagingarchive.net/collection/cptac-luad/) | 38 radiology subjects (244 overall incl. pathology), radiology 45 GB | Adenocarcinoma only | Yes | DICOM | CC BY 4.0 (page is inconsistent: 3.0 appears in places) | TCIA | Small, cancer only. |
| [Mendeley "Lung Cancer CT for Federated Learning"](https://data.mendeley.com/datasets/2tp26b6bzw) | 3,200 slices: 1,310 malignant, 905 benign, 985 normal | malignant / benign / normal | **None** | 224x224 grayscale PNG | CC BY 4.0 | Direct | Source hospital not stated, no IDs, tiny resolution. Treat as an extra noisy source at best; likely re-sampled from other public sets (**UNVERIFIED**, check for overlap with IQ-OTH/NCCD before using it). |
| NLST | Large screening trial | n/a | n/a | n/a | Requires an access application | n/a | Excluded: approval wait. Not opened (**UNVERIFIED**). |

### 1.2 What this means for "several sources"

1. Only two sources have both normal and malignant from one site with free access: **IQ-OTH/NCCD** and the **Kaggle set**. Everything else on TCIA is cancer-only.
2. If you add TCIA positives and keep normals from Kaggle, class becomes confounded with source and the model will learn source (DeGrave). Mitigations, in order of preference: (a) use TCIA only inside a within-source contrast (tumour-bearing vs tumour-free slices of the same patients, using the bounding boxes; this is my suggestion, and note "tumour-free slice of a cancer patient" is not "normal"), (b) use TCIA only as extra positives with source-balanced sampling and a source-adversarial/GroupDRO penalty, (c) don't use it for the headline metric.
3. Subtype classification (adeno/squamous/large) can be trained from Lung-PET-CT-Dx (best), plus TCGA/CPTAC for squamous/adeno, but there is no public external normal-vs-cancer test set beyond IQ-OTH/NCCD. Keep subtype and malignant-vs-normal as separate claims.
4. DICOM to PNG conversion matters: fix the window (e.g. lung window) and resampling once, and apply the same pipeline to every source, otherwise the converter becomes a shortcut. The JPG compression in IQ-OTH/NCCD should be simulated on the DICOM sources (section 2.5).

## 2. Methods: what the evidence says

Honest summary first: there is very little CT-specific, small-data, 2D-slice evidence. Most citations below are from natural images, chest X-ray or segmentation. Treat effect sizes as hypotheses to test on your own leave-one-source-out, not as expected gains.

| Method | Source | Evidence | CT-specific evidence / expected effect | Verdict for this project |
|---|---|---|---|---|
| ERM done well (strong augmentation, good model selection) | [Gulrajani and Lopez-Paz, DomainBed](https://arxiv.org/abs/2007.01434) | A carefully tuned ERM matched or beat 14 DG algorithms (no competitor better by more than ~1 point averaged) on natural-image benchmarks | None for CT | Baseline to beat. Most fancy DG methods will not clearly help. |
| Recalibrating threshold / prior with a few target labels | [Godau et al. 2023 (preprint)](https://ar5iv.labs.arxiv.org/html/2303.12540), [Ma et al., MICCAI 2022](https://arxiv.org/abs/2207.00769), [Roschewitz 2023](https://www.nature.com/articles/s41467-023-42396-y) | Prevalence shift needs recalibration; unsupervised realignment helps under acquisition drift | Shown for liver fibrosis, COVID severity, chest X-ray. Not for lung-CT cancer. Your DINOv2 result (AUC 0.80 but spec 0.20) is the textbook case. Honest caveat: it fixes the cut-off, **not** the AUC. | **Do first.** Cheapest, and tells you whether AUC 0.80 is real. |
| Per-domain feature standardisation / CORAL | [Deep CORAL](https://arxiv.org/abs/1607.01719), [CORAL chapter](https://arxiv.org/abs/1612.01939) | Aligns 2nd-order statistics of source and target features, benchmark gains on natural images; authors note it ignores higher-order structure | No CT evidence found | Cheap on frozen embeddings (fit a mean/covariance per source, whiten, then logistic). It uses **unlabelled target features at test time**, so report it as transductive. Risk: if class prevalence differs between sources, standardising removes real signal along with the shift. |
| Frozen foundation encoders vs fine-tuning | [DINOv2 radiology study](https://arxiv.org/pdf/2312.02366) (linear probe 0.759 vs fine-tune 0.769 on NIH CXR, one row, metric not named), [Frozen embeddings discard small-lesion signal in CXR (2026 preprint)](https://arxiv.org/pdf/2606.11606), [Merlin](https://arxiv.org/pdf/2406.06512) (CT linear probe, 3D, VLM) | Frozen probes are close to fine-tuning on average, but can lose small-lesion detail | No external 2D-slice chest-CT study found. Small lung lesions on one slice are exactly the case frozen embeddings may miss. | Keep frozen as the main arm (cheap, less overfit on ~1000 images). Fine-tune only last blocks / LoRA as a second arm. |
| MedSigLIP | [Model card](https://developers.google.com/health-ai-developer-foundations/medsiglip/model-card), [MedGemma report](https://arxiv.org/pdf/2507.05201) | Evaluated on CXR, pathology, dermatology, ophthalmology; CT/MRI slices were in training, but no CT evaluation reported | None | Run once as an encoder in the existing embed_compare protocol; expect nothing in particular. Gated access, so factor in the approval wait. |
| Intensity / window / noise / JPEG augmentation | [BigAug (Zhang 2020)](https://arxiv.org/abs/1906.03347) | Stacked intensity, noise and blur transforms cut unseen-domain Dice drop to ~11% vs ~39% for conventional augmentation, on MRI/ultrasound segmentation. Authors argue CT shifts are smaller. | Not CT, not classification | Most plausible cheap training-side gain; includes randomised window width/level, Gaussian noise, blur, JPEG quality 30-95, resolution jitter, random crop/rescale. Ablate each; do not assume. |
| Source-balanced sampling | general practice; see [SubpopBench](https://proceedings.mlr.press/v202/yang23s.html) | Class/group reweighting is the strongest simple baseline in several settings | No CT evidence | Cheap; mandatory when sources differ in size. |
| GroupDRO | [Sagawa et al. 2020](https://arxiv.org/abs/1911.08731) | Worst-group accuracy +10 to 40 points **only with strong regularisation**, in spurious-correlation benchmarks with known groups. [SubpopBench](https://proceedings.mlr.press/v202/yang23s.html) finds algorithms help only for some shift types. | None for CT | Only meaningful with 3+ sources; with two it degenerates. Low priority. |
| Domain-adversarial training (DANN) | [Zech 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764) shows the problem; DANN itself not fetched (**UNVERIFIED** here) | Unstable on small data; gains in DomainBed are not reliable | None | Likely **not** worth it with ~2-3 small sources. |
| Test-time adaptation (e.g. BN statistics, entropy minimisation) | [Tent](https://arxiv.org/abs/2006.10726) | Gains on corruption benchmarks (ImageNet-C) | None for CT; EfficientNet BN-stat adaptation is easy to try, but entropy minimisation with a prevalence-shifted, small target can collapse | Try BN-stat re-estimation only, as a cheap sanity arm. |

### 2.1 What is likely NOT to work

- Adding MORE slices from the same Kaggle set or heavier augmentation of it: the failure is source shift, not data volume.
- Fine-tuning EfficientNet-B0 end to end on 1000 slices again, even with new augmentation, and trusting an internal split. Internal F1 is not a signal here.
- Domain-adversarial training and GroupDRO with only 2-3 domains and ~100 external cases: too little data to tune and to validate.
- BiomedCLIP: already 0.60.
- Using TCIA positives with Kaggle normals: confounds class with source (section 1.2).
- Hoping thresholding alone raises AUC: it does not.
- Zero-shot text prompts on CT slices: no evidence found, and CT is not an evaluated MedSigLIP domain.

### 2.2 Recalibration protocol (concrete)

Fit the logistic head on source data, then choose the operating point on **k labelled target cases** (k = 10, 20, 40 per class, repeated draws), and evaluate on the rest, split by case. Report sensitivity at 90% specificity and the whole ROC. If the target AUC is ~0.8 and stays ~0.8, a threshold fix gives a usable but weak classifier; if it falls to ~0.6 after case-level splitting, the signal was partly slice leakage inside IQ-OTH/NCCD.

## 3. Evaluation protocol

1. **Unit of analysis is the case, not the slice.** Slices from one scan are highly correlated. Parse the IQ-OTH/NCCD case ID from filenames (**UNVERIFIED** that they carry one; if not, cluster by series appearance or treat the 300 slices as a single unreliable sample). Aggregate slice scores per case (mean of top-k slice scores) and report both slice-level and case-level metrics.
2. **Leave-one-source-out (LOSO):** train on all sources but one, test on the held-out source. With only Kaggle and IQ-OTH/NCCD as dual-class sources this is two folds. Add TCIA tumour-bearing vs tumour-free slices as a third, within-source fold.
3. **Primary metric:** malignant vs normal AUC at case level, with bootstrap (resampling cases) 95% CI. Also report sensitivity at fixed 90% and 95% specificity, and calibration (reliability plot, Brier score, ECE) before and after recalibration. Benign: report separately; do not fold into the primary metric. Benign cases are only 15.
4. **Freeze the protocol before looking at the test set.** Choose the encoder, augmentation and head on source-only validation (grouped by case), then touch IQ-OTH/NCCD once. Reusing IQ-OTH/NCCD for tuning makes it a validation set; keep a second, untouched check if possible.
5. **How many cases are enough (my calculation, Hanley-McNeil approximation from [Hanley and McNeil 1982](https://math.ucdavis.edu/~saito/data/roc/hanley-mcneil-auc.pdf)).** With IQ-OTH/NCCD's 40 malignant and 55 normal cases:

| True AUC | Approx. 95% CI half-width |
|---|---|
| 0.80 | about +/- 0.09 (0.71 to 0.89) |
| 0.90 | about +/- 0.07 (0.83 to 0.97) |

For sensitivity at fixed specificity, with 40 malignant cases an observed 0.80 has roughly a 0.65 to 0.90 interval (Wilson-type proportion interval, my calculation); with 20 malignant it is roughly +/- 0.17. To tell AUC 0.80 from 0.90 reliably you need on the order of 100+ cases per class. So:
   - one external site of 95 cases can show "clearly better than chance" (AUC 0.51 vs 0.8 is detectable) but cannot rank two similar methods;
   - the 300-slice sample counts as fewer than 300 independent observations; the effective sample is cases (cluster/design-effect argument; I did not find a source I could cite for design effects in clustered ROC, so treat the exact size as **UNVERIFIED**).
6. **Duplicate/leakage audit before every run:** perceptual-hash dedup across all sources (Kaggle set and the Mendeley federated set may be re-hosted copies of the same images, **UNVERIFIED**), and check that the external set is not inside any training source.

## 4. Recommended order of work (solo, free Colab T4)

| Step | Work | Compute | Success | Failure / stop |
|---|---|---|---|---|
| 0 | Fix protocol: case-ID parsing for IQ-OTH/NCCD, dedup across sources, bootstrap CI code. No GPU. | CPU, <1 day | Case IDs recoverable and slices-per-case table produced | IDs not recoverable: downgrade all external claims to "exploratory" |
| 1 | Re-score existing DINOv2 embeddings: case-level AUC, threshold selection on k labelled cases, CORAL / per-source standardisation. | CPU only, embeddings exist | Case-level AUC >= 0.80 with CI lower bound > 0.65, and sens >= 0.80 at spec 0.80 after recalibration | AUC falls to ~0.6-0.65 at case level: embedding signal was leakage or site contrast; stop adding methods |
| 2 | Add MedSigLIP (after gated access is approved) and 1-2 other general encoders in the same embedding protocol. | One T4 session, ~1-2 h for ~2-3k images | Any encoder beats DINOv2 case-level AUC by a margin larger than the CI half-width (~0.09) | Within CI of DINOv2: no conclusion; pick the cheapest |
| 3 | Add data: Lung-PET-CT-Dx subset (download the manifest selectively by subject IDs, convert with one fixed window), used for subtype and tumour-bearing vs tumour-free contrast. Download ~tens of GB. | Disk/time heavy, little GPU | Subtype model evaluated on held-out patients by ID; the within-source contrast not worse than the cross-source one | No gain externally on IQ-OTH/NCCD: the extra TCIA data is not helping the headline task |
| 4 | Train arms with augmentation (window, noise, blur, JPEG) + source-balanced sampling on frozen features then last-block fine-tune/LoRA; compare with step 1 on identical splits. | 2-4 T4 sessions | External case-level AUC up by more than the CI half-width, consistent across seeds | No improvement beyond noise: stop; report that data, not method, is the bottleneck |
| 5 | Only if 1-4 show real signal: BN-stat TTA and GroupDRO as exploratory, with 3+ sources. | 1-2 sessions | Clear gain | Skip otherwise |

Cost: free Colab T4 with quota limits (exact quotas not verified); steps 1 and 2 are the main GPU users and are small. Realistic expected outcome: external case-level AUC around 0.7-0.85 at best with calibrated threshold; anything above ~0.9 on one external site of 95 cases should be treated sceptically (single scanner, single site, JPG, 15 benign).

### Claims to avoid in the product

Even a success here validates one external site with ~95 cases. It does not show clinical safety, and the existing literature on shortcut learning ([Zech](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764), [DeGrave](https://news.cs.washington.edu/2021/06/01/allen-school-researchers-discover-medical-ai-models-rely-on-shortcuts-that-could-lead-to-misdiagnosis-of-covid-19-and-other-diseases)) argues for a prominent "research prototype, not a diagnostic" statement and a second external site before any stronger statement.

## 5. Items I could not verify

- Kaggle IQ-OTH/NCCD page (403) and Kaggle origin and licence of the "Chest CT-Scan images" set; whether IQ-OTH/NCCD JPG filenames carry case IDs.
- Lung-PET-CT-Dx per-histology counts, and the letter for large cell (E on the TCIA page, "C" in a secondary snippet).
- Histology counts in NSCLC-Radiogenomics; per-subject CT availability in TCGA/CPTAC.
- LUNA16 column definitions and file format (not on the Zenodo page).
- Overlap between the Mendeley federated set and other public sets.
- NLST (not opened); DANN literature (not fetched); any chest-CT-specific MedSigLIP or DINOv2 external 2D-slice study (none found).
- Colab free-tier quota values.
