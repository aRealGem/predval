# Transcript

Pred Val is short for Prediction Validator. It checks a simple thing: when a model says eighty percent, do we actually see the outcome about eighty percent of the time?

Let’s try it with ten cases. The model gives each one an eighty percent chance of the same outcome. So we’d expect eight. In our made-up example, six happened. That’s a gap worth looking at, but ten cases alone don’t prove the model is off.

PredVal starts with the original predictions, then tries three corrections: a shift, a shift plus a change in spread, and a flexible curve. These are different hypotheses about what's wrong, not grades for how good the model is.

Rung zero changes nothing. We compare original probabilities with observed outcomes. If forty percent predictions line up with about forty events per hundred, that's what calibration looks like at that level. We still check uncertainty and other risk levels.

Rung one fits one number: an intercept shift on the log-odds scale. If risks are too high across the board, turn them all down. The percentage-point changes need not be equal, and the ordering stays the same.

Rung two also fits a slope. Here the low risks are too low and the high risks too high. A slope below one pulls both ends toward the middle. A slope above one can do the opposite when predictions aren't spread out enough.

Rung three fits a smooth curve. Here the middle is too high but the ends are roughly right. The curve can adjust that region without making the same correction everywhere. It's also easier to fit noise, especially when data are sparse.

PredVal fits on some groups and scores on others. It picks the simplest correction with a supported improvement in Brier score. A higher rung means a more flexible correction, not a worse model. And no proven improvement doesn't mean the original was calibrated.

Suppose model A says twenty, fifty, and eighty percent, but observed rates are five, seventeen, and forty-four percent. One overall shift can fit that large error. Model B misses only in the middle: forty-seven percent instead of fifty. A curve could fit that much smaller error. So yes, if a model independently verifies well without correction, prefer its raw probabilities. But the rung does not rank model quality.

Many studies leave this question open. In a twenty twenty-five review of fifty-six implemented models, only thirty-two percent were assessed for calibration during development and internal validation. A U C measures how well the model orders risk. Even a model that ranks beautifully can give a misleading thirty percent risk.

The useful conclusion is not just that a correction fits. Pred Val asks whether the original risks are detectably off, whether the simplest repair still helps on held-out groups, and whether a repair makes predictions worse. It reports uncertainty, and can show if a finding depends on one group. That's better evidence about whether to trust a risk number here. It is not proof the model is ready for clinical use.

Find the videos, examples, and references in the Pred Val GitHub repository.
