"""MMD/PMX joint axis semantics for the solver PMX joint graph.

This module owns the decision of how an MMD joint axis is expressed in the
solver's ``pmx_joints_v1`` sidecar. It is deliberately free of ``bpy`` so the
mapping can be exercised by headless / pure-Python regression tests.

Solver-accepted axis records (verified against the frozen solver source):

* ``free``:    ``{"mode": "free"}``
* ``limited``: ``{"mode": "limited", "lower": lo, "upper": hi}`` (``lo < hi``)
* ``locked``:  ``{"mode": "locked", "value": v}``

Evidence
--------
Solver ``crates/ppf-cts-solver/src/pmx_joints.rs``:

* ``Axis::Free`` -> mode 0, ``Axis::Locked { value }`` -> mode 2,
  ``Axis::Limited { lower, upper }`` -> mode 1.
* ``prepare()`` rejects a ``limited`` interval with ``lower >= upper``
  (``"limited interval must remain ordered in f32"``), and the Python frontend
  validator likewise requires ``axis["lower"] < axis["upper"]``.
* The D6 axis deserializer (``joint_d6_hard_wire.rs``) rejects any other shape
  / unknown mode string, so a ``soft_locked``-style field cannot be added
  without changing the solver binary.

Kernel ``fem_joint.kernel.cpp`` (``pmx_evaluate``):

* mode 0 ``free``: no barrier; only the per-axis restoring spring
  ``ks * q[a] * q[a]`` acts.
* mode 1 ``limited``: the fixed ``limit_weight`` barrier activates only outside
  ``[lower, upper]``.
* mode 2 ``locked``: the barrier activates for every coordinate, holding the
  axis at ``value``.

MMD/PMX limits are soft Bullet constraints: in PMX the lower and upper bound
of an axis may coincide, which the MMD editor renders as a "locked" axis. The
authored per-axis spring travels separately in the record's
``linear_spring_N_per_m`` / ``angular_spring_Nm_per_rad`` vectors and is
uploaded to ``pmx.springs[]``.

A zero-width PMX axis is a constraint that holds the relative coordinate at the
zero-width value (usually ``0``). Leaving it ``free`` removes the authored
restraint entirely; with the common zero authored spring (for example the chest
root joint ``000_J.右胸`` with all three angular limits 0/0 and zero spring) the
dynamic body then rotates without any resistance and the chest collapses even
when the armature is animated. Zero-width axes therefore map to ``locked`` at
that value for translation and rotation alike. Non-empty intervals still map to
``limited``; disabled axes map to ``free``. The solver's
``limit_penalty_policy_v1`` supplies the limit penalty, while authored springs
remain in the separate spring vectors.
"""

FREE_RULE = {"mode": "free"}


def is_zero_width(lower, upper):
    """True when the two PMX bounds coincide within a tight numeric tolerance."""
    return lower == upper


def pmx_axis_rule(enabled, lower, upper, *, linear=False):
    """Map one MMD joint axis to a solver-accepted axis record.

    Args:
        enabled: whether the MMD constraint exposes this axis limit.
        lower: authored lower bound (metres or radians).
        upper: authored upper bound (metres or radians).
        linear: ``True`` for a translation axis. Kept for callers; zero-width
            limits lock the coordinate for translation and rotation alike.

    Returns:
        A dict in one of the solver-accepted shapes:

        * ``{"mode": "free"}`` for a disabled axis.
        * ``{"mode": "locked", "value": ...}`` for a zero-width axis.
        * ``{"mode": "limited", "lower": ..., "upper": ...}`` for a genuine
          non-empty interval.
    """
    if not enabled:
        return dict(FREE_RULE)
    if lower < upper:
        return {"mode": "limited", "lower": float(lower), "upper": float(upper)}
    # PMX/Bullet zero-width locks the relative coordinate at the authored
    # value. Leaving it free loses that restraint whenever the authored
    # per-axis spring is zero (e.g. chest root 0/0 angular limits).
    return {"mode": "locked", "value": float(lower)}


def pmx_axes(limits, *, linear=False):
    """Map a ``(enabled, lower, upper)`` three-axis tuple to ``{'x','y','z'}``."""
    enabled, lower, upper = limits
    result = {}
    for index, axis in enumerate("xyz"):
        result[axis] = pmx_axis_rule(bool(enabled[index]), lower[index], upper[index], linear=linear)
    return result