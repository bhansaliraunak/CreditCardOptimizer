---
document_type: reference
reference_type: forex
title: India Forex Markup Reference
source: https://www.rbi.org.in/
---

# India Forex Markup Reference

Shared reference for foreign-currency markup concepts. Card files cite this and
record only their own `forex_markup` value.

## What the markup is
- The forex markup is a percentage fee added to every foreign-currency
  transaction, applied on the converted INR amount, plus 18% GST on the markup.
- Typical Indian consumer cards charge **~3.5%**; travel-focused and premium
  cards often charge lower (e.g. ~1.5%–2%) as a selling point.

## How to read a card's value
- Each card's `forex_markup` front-matter field holds its specific rate, or a
  note that the rate is unverified and must be confirmed from the MITC/tariff
  sheet.
- Points/miles earned on forex spends vary — some cards accelerate forex earning
  (e.g. HSBC TravelOne), others earn only base rate (e.g. HDFC Millennia).

## Why it matters for optimization
- Reward value on international spend must be netted against the markup + GST
  before a card is deemed "good for forex". A high earn rate can be cancelled out
  by a high markup.
