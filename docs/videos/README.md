# PredVal video guides

December 2026 · Synthetic U.S. English narration using [Piper's LJ Speech voice](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md).

## Overview

[Download the overview MP4](predval-overview.mp4) · [Transcript](predval-overview-transcript.md) · [English captions (WebVTT)](predval-overview.vtt)

Calibration asks whether predicted risks agree with observed outcomes. The four rungs test corrections of increasing flexibility, not increasing severity. The numeric examples in this video are fictional. See the [technical specification](../spec.md) and the [review on reporting of implemented clinical prediction models](https://pmc.ncbi.nlm.nih.gov/articles/PMC12212251/).

## From files to findings

[Download the how-to MP4](predval-how-to.mp4) · [Transcript](predval-how-to-transcript.md) · [English captions (WebVTT)](predval-how-to.vtt)

- [Input specification](../spec.md): saved probabilities, a cohort table with binary outcomes, and a YAML configuration declaring the outcome and grouping.
- [GUSTO-I example](../../README.md#second-example-gusto-i-a-different-cohort-shape): install the example dependencies and run the documented script. Building its inputs fetches public source data; the PredVal evaluation itself runs locally.
- [Frozen PCam HTML report](../../tests/golden/pcam/report.html): download and open locally; search for `p4m_reg_vl`. The calibration slope interval excludes 1, but the held-out Brier gain interval for rung 2 crosses 0. The full report marks the repair benefit unproven. Replaying the PCam pipeline requires the fixture files or a local campaign checkout; opening the frozen report does not.

The guides explain evaluation on a cohort. Neither a detected fault nor a supported repair is a clinical-use decision.
