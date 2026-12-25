# Pilot decision: proceed with a bounded extension

2026-09-12. Reviewed retained pilot_v1_20260912 CSVs and integrity_audit.json before final instance generation/performance. This decision does not assert publishable novelty.

Correctness/integrity gate passed: 2,430 pilot runs and432 tuning runs have planned counts/budgets; no reported run failures; all initial physical tuples coupled; proposal accounting and traces complete. Decoder/DP test evidence is retained by the coding agent and will be inspected before final delivery.

The performance gate passes in a nondegenerate interacting condition. For directed path n12,k6, block-minus-key mean gaps on physical instances100,101,102 are0.0501609631,0.0302622215,0.0199379851; two exceed0.02 and all have the same sign. Full-order controls also show repeatable differences, but those controls alone would be insufficient to justify a difficult-problem contribution.

The proposed explanation has diagnostic support. At n12,k6 and perturbation sigma0.05, the block decoder crosses subsets in99.4% of500 probes, with membership distance0.3897 and shared-order distance0.4956. Keys at that sigma yield membership distance0.0490 and shared-order distance0.1051. At sigma1e-6, block membership is unchanged but within-shared-order distance is0.1535, while lex membership changes0.1000 with shared-order distance0. This separates the membership/order scales. Probe distributions differ from adapted optimizer states; these observations do not prove causal mediation.

Numeric gate independently shows loss of resolution (n20,k20 spacing512 near the maximum), out-of-range normalized endpoints and overflow at larger sizes. These are established floating-point consequences and cannot justify a novel theorem claim.

Literature gate is narrowly satisfied for a controlled technical evaluation of this combined configuration, not a broad discovery. Strong precedents exist. Expansion will test whether the pilot difference survives wider sigma tuning, independent instances, an established rooted k-TSP formulation, and a boundary-policy sensitivity control. Native public fixed-k benchmark data were not verified; generated geometric k-TSP instances must be labeled as such.

No second optimizer is added: the most pressing ambiguity is tuning/boundary policy within the selected CMA-ES wrapper. No adaptive encoding algorithm is proposed. The final paper will explicitly limit inference to small exactly solved instances and the evaluated wrappers. A failed held-out selection rule is an acceptable result.
