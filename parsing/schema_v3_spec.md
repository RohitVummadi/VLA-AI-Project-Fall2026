# Schema v3 — Annotation Specification

**Status:** FROZEN for the 150-text held-out batch
**Date:** Nov 8, 2026
**Author:** Student C (Isaac Rostron)
**Applies to:** held-out annotation batches and parser `parsing/intent.py` v3

---

## 1. Purpose

This spec defines how reasoning texts from the Alpamayo models map to a
structured intent schema. It is used by two independent annotators to label
held-out texts and by parser v3 as the rule specification.

After this document is frozen, neither annotator nor parser rules may be
changed based on scoring against the held-out batch. If v3 fails to meet the
85% accuracy threshold on the held-out set, label a new batch for the next
test iteration — do not modify v3 against the batch it failed on.

## 2. Schema — exact strings

```json
{
  "long":  "STOP | DECELERATE | MAINTAIN | ACCELERATE | UNSPECIFIED | UNKNOWN",
  "lat":   "KEEP | LANE_CHANGE_LEFT | LANE_CHANGE_RIGHT | TURN_LEFT | TURN_RIGHT | NUDGE_LEFT | NUDGE_RIGHT | UNSPECIFIED | UNKNOWN",
  "yield": true,
  "cause_entities": ["list", "of", "strings"]
}