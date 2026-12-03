# Integration Pilot 3 partial results

**EXPLORATORY, failed pass rule (mcns s1 flatness 5.4% > 5%); B dropped.**

| Wiring | Seed | Updates completed | Status | Best-checkpoint held-out 80-step OU error | Integration gain | Running-best validation improvement over last 8,000 updates |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `mcns` | 0 | 40,000 | Complete | 6.205° | 0.9657 | 4.7% |
| `mcns` | 1 | 40,000 | Complete | 7.448° | 0.9625 | 5.4% |
| `fafb` | 0 | 21,000 | Interrupted | — | — | — |
| `fafb` | 1 | 0 | Not run | — | — | — |

The completed-fit held-out metrics come from the original run log. Both selected checkpoints were at update 40,000. The pass rule required gain ≥ 0.9 and running-best validation improvement < 5% for every fit. One completed fit failed flatness, so the overall pass rule failed.

The unchanged [learning-curve CSV](integration_pilot3_learning_curve.csv) contains all 101 recorded validation rows. The interruption preceded the combined held-out CSV and checkpoint archive. No fits were rerun.
