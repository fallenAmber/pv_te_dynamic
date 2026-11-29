"""
pv_te_monitoring.src

Shared Transfer-Entropy monitoring library used by both the DKASC
(Alice Springs) and PVDAQ (Las Vegas) analyses.

This package exists so that DKASC and PVDAQ never call two different
implementations of the same information-theoretic function. Every
number that goes into the journal manuscript should trace back to a
function in this package, not to a one-off snippet living inside a
notebook cell.
"""
