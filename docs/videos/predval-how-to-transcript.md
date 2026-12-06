# Transcript

PredVal checks whether the risks a model predicts match what actually happens. Here's how to go from files to a result you can explain.

Start with three inputs. Saved probabilities go in one Parquet file. The observed outcomes go in a cohort table. A YAML file tells PredVal which outcome and groups to use. No prediction is not the same as zero risk.

Notice what's missing: the model itself. You don't need the weights or a live endpoint. PredVal works with the predictions someone already made.

To try an example, run the two commands on screen. The example fetches public Gusto data and builds the inputs. PredVal's evaluation runs locally and writes an HTML report.

Now look at a frozen report from a different example. This model's calibration slope is above one, and the interval excludes one. That's evidence of a calibration problem. The held-out gain for the correction crosses zero, so its benefit is unproven.

Read the report in this order: who was scored, whether the risks were off, and whether a fix helped on held-out groups. Finding a problem and proving a fix are two different things.

Find the code, worked examples, and references in the PredVal GitHub repository.
