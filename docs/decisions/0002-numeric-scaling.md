# Fit numeric scales once and reuse them

**Status** · Accepted

## Context

A single extreme value can dominate a full range. Repeated observations can
make the interquartile range zero even for a nonconstant column. Interpolating
discrete observations can introduce values outside their support.

## Decision

Use the declared numeric type. For scaling, select Hyndman–Fan type 1 for discrete features
and type 8 for continuous features. Center at the median. Try the interquartile
range, interdecile range and full range in that order. Apply the same fitted
parameters to incoming queries.

## Consequences

Median centering and IQR scaling share the default structure of scikit-learn's
[RobustScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html).
Mixdex uses type-specific quantiles and automatically tries wider intervals.
With 80 zeros and 20 ones, type 1 gives a zero IQR and an interdecile range
of one. If both central widths fail, the full range gives the most extreme
observations direct influence on the scale. Accept the first positive finite
width that keeps both scaled extrema and their difference finite. This
allows narrow columns at large offsets. Two finite extrema can still
overflow when subtracted. These checks cover one training column only.
Rounding can merge distinct coordinates or change neighbor order.

In exact arithmetic the median cancels from pairwise numeric differences.
For a fixed total weight, the influence per unit is proportional to the
feature weight divided by the fitted width. A small width can amplify
noise. Large differences remain large after scaling, and transformed
values are unbounded on new data. Select weights and compare scaling
methods on representative data if accuracy or search cost matters.

## Verification

See [definitions](../distance-bounds.md#quantiles), [scale selection](../../src/scale.cpp),
[quantile tests](../../tests/cpp/test_quantile.cpp) and [fallback cases](../../tests/cpp/test_scale_validation.cpp).
