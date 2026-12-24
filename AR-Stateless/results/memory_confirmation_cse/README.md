# ×1 versus ×3 attack memory on CSE-CIC-IDS2018 (unseen seeds 75–84)

Same design as `../memory_confirmation/`, on the third dataset. Rule fixed before running:
UNSW-style forgetting reduction with one-sided paired t and exact sign-flip both p < 0.05, and
final BAcc not lower by more than 1 point.

| 1% target | ×1 | ×3 |
|---|---|---|
| Final BAcc | 81.59 | 82.58 |
| Forgetting | 7.39 | 6.69 |

Forgetting fell by 0.70 points (8 of 10 seeds; paired t p = 0.162, exact sign-flip 165/1024):
**not confirmed**. The ×3 trade-off is confirmed on UNSW-NB15 and CIC-IDS-2017 only.

Provenance strings were removed; numbers are unchanged.
