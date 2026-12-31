# Observability decomposition — Amendment 2 (FINAL)

Fixed before the restricted CPU P0a/P0b results. The original design and Amendment 1, including their failed gates, remain part of the record.

## Reviewed findings (verbatim from MD Ali Ashraf Yad)

> (a) the model C eligibility rule (no unit within 10h of a switch) is
> unsatisfiable for a capped-ReLU trajectory: near-switch fraction
> was 1.9e-5 to 3.5e-5 but nonzero on all 10 points; this is a
> design error;
>
> (b) ignoring eligibility, C Jacobian errors were 2.5e-4 to 1.1e-2,
> 8/10 above 1e-3: the local linear theory does NOT hold for model C
> (piecewise-smooth finite-time map). This is a reported negative
> result, not a pass.

**Numerical record correction:** the Amendment 1 summary (commit `2f2199e4a8cf8566e77822469249472f451c73d2`) contains nine of ten C errors strictly above 1e-3 (draws 0, 1, 3, 4, 5, 6, 7, 8, 9); draw 2 is below it. All ten are ineligible under the original window. The quoted wording is retained verbatim on request; the correct observed count is **9/10**. The design error and negative result refer to the tested C trajectories, not a proof that every capped-ReLU trajectory has a near-switch unit. No failed gate is relabelled as a pass.

## Consequences (verbatim)

> Consequences: all Jacobian-based analyses (P0b, observability index,
> first-order theory claims) are restricted to model A. Model C remains
> in P1-P3, which use no derivatives. P0a is required for both models.
> No threshold changes. NO further amendments: if P0a (A or C) or P0b (A)
> fails, the pilot stops.

The original P0a applies to all 120 R cases (60 per model A and C), development seeds 0, 1, 2 only, with the original 10 draws per R-low/R-high cell and PCG64(40000 + 100*seed + draw). P0b uses only the 60 model A R cases, the existing exact-AD TRF solve, and the unchanged condition-number and recovery criteria. C has no P0b recovery, condition-number, observability-index, or first-order theory result. Its derivative-free P1–P3 design remains unchanged. P0c and P0d are not rerun here: their historical A/C results are preserved separately.

Preserve the Amendment 1 summary byte-for-byte as `p0_summary_amendment1.txt`; the original `p0_summary_original.txt` also remains unchanged. Write the new `p0_summary.txt` with PASS/FAIL for P0a A, P0a C and P0b A. Stop on any failure, including when a required criterion cannot be evaluated; no further amendments, threshold changes, reserved seeds 40–49, GPU jobs or Kaggle runner. No changes to the earlier design documents or exploratory diagnostic.

AI-use disclosure: ChatGPT prepared this final amendment from MD Ali Ashraf Yad's prescribed wording and verified the count against the saved Amendment 1 result before implementation or the restricted run.
