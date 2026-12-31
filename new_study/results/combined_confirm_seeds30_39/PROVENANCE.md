# Combined-objective runs, seeds 30–39 — provenance

## Git history (verified 2026-12-31)

Repository: donti507/chessfly; branch: duan-principle-v1.

- Design freeze: `88fab631304f82cbf5aaddc251cd22dd75f194fb` (2026-12-31 15:19:12 UTC).
- Implementation: `cf890d3481fdf11ce2ace0e1be24052206d76232` (2026-12-31 15:24:06 UTC).
- PR #22 opened: 2026-12-31 15:24:29 UTC.
- Merge: `41e743076e6a8cffc3454c88fdea63f2b7c82261` (2026-12-31 15:50:23 UTC).
  Merge parents: `d72171e6423e60de47cc0a8ad4609026589df8f8` and
  `cf890d3481fdf11ce2ace0e1be24052206d76232`.

Verified via GitHub branch commit history and PR #22 metadata. The available
local git log does not contain PR #22 (it ends at PR #18 and a local
scoring-window commit); direct git ls-remote failed with an SSL certificate
error. The GitHub API history supplies the verified full merge SHA.

PR #22 was opened before the runs, and according to the supplied run account
the runs were done afterwards on Kaggle from commit `cf890d3`; the run-side
commit and chronology cannot be independently checked without the logs.

## Kaggle run metadata

| Model | Notebook name | Notebook version | Dataset | Run dates |
|---|---|---|---|---|
| A | not provided | not provided | duan13 (reported) | not provided |
| C | not provided | not provided | duan13 (reported) | not provided |

## Expected export hashes

These are the supplied SHA-256 values for the analysed .txt copies.
No original CSV or .txt export was attached in this turn, and the workspace
and Library searches did not locate those exports. No comparison can be
performed; there are zero verified matches and zero verified mismatches,
and twelve unverified expected hashes. No file was altered to match a hash.
The result numbers appended to CONFIRM_COMBINED.md are copied from the supplied
instructions and have not been independently recomputed.

| Expected export | Supplied SHA-256 | Verification |
|---|---|---|
| A/candidate_cost.csv | 7e737ac9d956c84c737994971fedcde4deb9dcb21207c89c19e0ace99d94ceba | not provided |
| A/failures.csv | 7bf245222133a5c40c92564ab2e1b8090b01e13018a45dda245cdaaa32992f92 | not provided |
| A/pending.csv | a6b37b660cf9752e6d624de7574166c693cede759c3dc84fafda9c693c8c469a | not provided |
| A/per_seed.csv | 328795b19e981f7c6220cc21f5cc421a5e936087374e2103707e0292421b38c4 | not provided |
| A/source_cost.csv | 38b32276971acf3a2e11633cfb487d2955e95917c4e17d4e7c85c3d6d0457bdf | not provided |
| A/stats.csv | 41e4c8bf9f668dfb0abf8911b49d345e3e164427ad63bab99d5ae537df3811be | not provided |
| C/candidate_cost.csv | b3c77b592e87a74c943537519aa54c20f37e970b3af47749499d6221454c8ff5 | not provided |
| C/failures.csv | 5e606b7e11da8f06a101453421fe41d229b1bdce4285768690295468f3cedab8 | not provided |
| C/pending.csv | f5a7219d729f8ba27c0da201eae3716f109a1de3d66ceb8cb9007e00f87e6f99 | not provided |
| C/per_seed.csv | 6db5b986f948770d8b14c45eb91df931698c419f233d25e7bc8cf4f66ff8558e | not provided |
| C/source_cost.csv | fb87510767e90e8a9ff8f8fc5003a9b56488c4f72fec6b3a436c04154b8b9d57 | not provided |
| C/stats.csv | fdd4f7e752e12b8edf496bf68b2534fabeb7973f74f468dc5fe1dceab330bb73 | not provided |

## Missing

- A/candidate_cost.csv, A/failures.csv, A/pending.csv, A/per_seed.csv,
  A/source_cost.csv, A/stats.csv.
- C/candidate_cost.csv, C/failures.csv, C/pending.csv, C/per_seed.csv,
  C/source_cost.csv, C/stats.csv.
- combined_design.json for each run (or shared original).
- All A and C worker logs (original names and counts not provided).
- A and C Kaggle notebook names, version numbers and run dates.
- Model C seed 32 is reported absent from all C outputs and was not re-run
  or imputed. Its absence cannot be independently verified here because
  all C exports are missing.

## Committed file checksums

The two empty .gitkeep files preserve A/ and C/ in Git until the real exports
are supplied; they are not experiment data.

```text
sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  new_study/results/combined_confirm_seeds30_39/A/.gitkeep
sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  new_study/results/combined_confirm_seeds30_39/C/.gitkeep
sha256 cdbecb8c15cc55581fed5919c127ed4df99051f3f7aa56264cccaab2871b00ac  new_study/code/duan_pilot/CONFIRM_COMBINED.md
```

PROVENANCE.md's own final SHA-256 is recorded in the PR description rather
than inside itself, since inserting its digest would change its bytes.

AI-use disclosure: ChatGPT prepared this provenance record and appended
the reported results verbatim under MD Ali Ashraf Yad's instructions.
No experiment was executed, no missing result was reconstructed, and no
source code was changed.
