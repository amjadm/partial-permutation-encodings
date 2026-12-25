# Analysis amendment01: integrity grouping and relabeling noise

2026-09-12, during final execution and before the article lead inspected held-out outcomes. No experiment settings, frozen selections, primary contrasts or primary inference are changed.

1. Training trace monotonicity must group by sigma as well as family,n,k,instance,seed,label,method. Otherwise separate tuning runs are incorrectly mixed. Add tuple-feasibility, run-ID uniqueness/full-grid and stored optimum consistency checks.

2. The FINAL_V1 noise-adjusted label variance subtracts mean within-label seed variance/3 from variance of label means. Because initial candidates are coupled across labels by seed, within-label seed variation can include a shared initialization effect. Subtracting it in full can bias that simple estimate downward. Preserve the originally specified quantity as descriptive only, and do not treat its sign as evidence that labels do or do not matter.

Add a supplementary blocked estimate for each instance/method/condition using the balanced3label x3seed table of final gaps. Compute two-way additive residuals e_ls=y_ls-label_mean_l-seed_mean_s+grand_mean. Let MS_label=3*sum_l(label_mean_l-grand_mean)^2/(3-1), and MS_residual=sum e_ls^2/((3-1)*(3-1)). The supplementary label variance component is(MS_label-MS_residual)/3. Keep negative values. This removes additive shared-seed effects but still pools label-by-seed interaction with run noise. With only3labels and3seeds, it remains descriptive and imprecise. Report both estimates and qualify any labeling conclusion; no confirmatory label-sensitivity significance claim is authorized.

Rationale: review of design/analysis dependence, not outcome-dependent revision. Sol implements and tests the balanced-table calculation against a constructed additive label+seed case with a known zero residual; this is an analysis-unit check rather than a new experiment.
