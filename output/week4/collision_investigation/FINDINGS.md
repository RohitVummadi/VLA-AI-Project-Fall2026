# Dev-only collision investigation

Status: investigated, not validated.

Scored 242 of 300 dev clips with complete obstacle coverage. Flagged 5 clips (2.07%). Coverage: {'complete': 242, 'partial_temporal_coverage': 33, 'unavailable': 25}.

Recomputed using the pinned archived rectangle implementation. Every flagged box also overlaps under the independently implemented local rectangle test. Metadata and all 64 target timestamps were checked. Boxes in this archive use [x,y,yaw,length,width], unlike the local geometry function; explicit reordering avoids mixing layouts. No thresholds, filters, dimensions or offsets were changed.

Each flagged dev clip has a figure showing its largest overlap, a JSON case with first overlap, duration, maximum separating-axis margin and ego-relative obstacle center, and a row in the CSV. These inspect projected geometry; they do not establish physical collision or object identity.

Prior raw-data diagnostics on three selected clips found near-rig automobile tracks with centers about 0.9-1.0m forward and near the rig centerline; two persisted for several seconds. This supports a self-label or reference-convention hypothesis, but does not prove identity. Those selected diagnostics do not establish the cause for all dev cases. Vehicle rear-axle-to-body-center metadata alone does not establish the trajectory reference point.

Remaining validation: identify the overlapping actors using camera/track evidence and source-label definitions; verify rig/trajectory/body-center calibration and quaternion frame semantics. Only an evidence-supported correction should be versioned and followed by another GT check. Until then, do not present predicted overlap rates as validated collision accuracy. Do not remove nearby boxes or shift the footprint just to reduce this rate.

No additional GPU work or test trajectory evaluation was performed in this recomputation.
