---
document_type: reference
reference_type: fee_gst
title: India Credit-Card Fee & GST Reference
source: https://www.rbi.org.in/
---

# India Credit-Card Fee & GST Reference

Shared reference for how joining/annual fees and GST are treated. Card files cite
this instead of re-explaining GST and tier bands per card.

## GST on card fees
- GST of **18%** applies to credit-card joining fees, annual fees and most
  charges. Example: a ₹1,000 annual fee costs ₹1,180 all-in.
- **Fee-tier classification uses the fee *excluding* GST** (see
  `classify_fee_tier` / `strip_gst` in `src/credit_optimizer/classification.py`).

## Fee-tier bands (excluding GST)
These mirror the `FeeTier` enum — the single source of truth.

| Tier | Label | Representative fee (higher of joining/annual, ex-GST) |
|---|---|---|
| tier_0 | No Fee / Lifetime Free | ₹0 |
| tier_1 | Basic | up to ₹1,000 |
| tier_2 | Mass / Core | ₹1,001–₹3,000 |
| tier_3 | Upper Mid / Affluent | ₹3,001–₹7,500 |
| tier_4 | Premium | ₹7,501–₹20,000 |
| tier_5 | Super Premium / Ultra | above ₹20,000 |

## Fee-waiver rules
- Spend-based annual-fee waivers are common but **never change the fee tier** —
  the tier reflects the sticker fee; waiver eligibility is a separate flag
  (`is_fee_waiver_eligible`).
- Each card records its own threshold in `fee_waiver_criteria`.
