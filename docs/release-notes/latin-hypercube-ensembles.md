# Compatibility and numerical changes

The Latin-hypercube indexing correction in PR #186 assigns distinct
coordinates to modal parameters using cumulative per-mode widths and places
mass fractions after number, geometric mean diameter and log10 geometric
standard deviation.

Earlier coordinates could overlap when affected parameters varied. Audit
saved specifications, seeds, source versions and actual design matrices for
unintended reuse of coordinates. Regenerate affected ensembles whose intended
independent varying inputs shared coordinates, and reassess their sensitivity
estimates and conclusions. Record the affected artifact and configuration
revisions and the replacement results.

Constant inputs and normalized compositions do not justify declaring every
historical ensemble invalid or every final fraction perfectly rank-correlated.
The indexing fix and regression tests do not establish that this historical
scientific validation has been completed.
