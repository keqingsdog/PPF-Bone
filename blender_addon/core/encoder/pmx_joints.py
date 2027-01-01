"""Read PMX joint records owned by participating armatures and MMD physics math."""
import json
import math
from functools import lru_cache
from statistics import median


MMD_REFERENCE_DENSITY_KG_M3 = 800.0
MMD_DEFAULT_IMPORT_SCALE = 0.08
MMD_MAX_DYNAMIC_MASS_RATIO = 100.0
PMX_MAX_STABLE_OMEGA_RAD_S = 2400.0
PMX_DAMPING_ALPHA_MAX = 0.9999
PMX_EQUIV_RADIUS_MIN_M = 0.005
_PMX_DAMPING_FIELDS = ('linear_damping_Ns_per_m', 'angular_damping_Nms_per_rad')


def compress_extreme_mmd_masses(
    masses_by_name,
    *,
    max_ratio=MMD_MAX_DYNAMIC_MASS_RATIO,
):
    """Softly compress extreme Bullet-era PMX dynamic mass ratios.

    Applies a strictly monotonic log-power curve around the log-median mass
    when ``max_mass / min_mass > max_ratio``, preserving the author's relative
    heavy-to-light hierarchy while preventing extreme mass ratios (e.g. 32000x)
    from shrinking tip bodies to sub-gram inertia and destabilizing IPC solves.

    Returns ``(adjusted_masses, compressed_count, raw_ratio, new_ratio)``.
    """
    valid = {
        name: float(mass)
        for name, mass in masses_by_name.items()
        if math.isfinite(float(mass)) and float(mass) > 0.0
    }
    if len(valid) < 2 or not math.isfinite(float(max_ratio)) or float(max_ratio) <= 1.0:
        return dict(masses_by_name), 0, 1.0, 1.0
    vals = list(valid.values())
    m_min = min(vals)
    m_max = max(vals)
    log_span = math.log(m_max) - math.log(m_min)
    limit = float(max_ratio)
    log_limit = math.log(limit)
    raw_ratio = math.exp(log_span) if log_span < 709.0 else float('inf')
    if log_span <= log_limit or log_span <= 0.0:
        return dict(masses_by_name), 0, raw_ratio, raw_ratio
    log_med = median(math.log(m) for m in vals)
    m_med = math.exp(log_med)
    gamma = log_limit / log_span
    adjusted = dict(masses_by_name)
    compressed_count = 0
    for name, m in valid.items():
        new_m = math.exp(log_med + (math.log(m) - log_med) * gamma)
        if not math.isfinite(new_m) or new_m <= 0.0:
            new_m = m
        adjusted[name] = new_m
        if abs(new_m - m) > 1.0e-6 * m:
            compressed_count += 1
    new_vals = [adjusted[name] for name in valid]
    new_ratio = max(new_vals) / min(new_vals)
    return adjusted, compressed_count, raw_ratio, new_ratio


def suggest_mmd_mass_multiplier(
    details,
    lower,
    upper,
    *,
    dynamic_names=None,
    reference_density=MMD_REFERENCE_DENSITY_KG_M3,
):
    """Estimate a density-normalized mass multiplier from proxy densities.

    Uses the log-median density of dynamic/hybrid bodies (when present, falling
    back to all bodies otherwise) targeting ``reference_density`` kg/m^3.
    Returns ``(multiplier, preferred, within_bounds)``.
    """
    rows = list(details)
    if not rows:
        return 1.0, 1.0, True
    if dynamic_names is not None:
        sample_densities = [float(d) for name, _m, _v, d in rows if name in dynamic_names and math.isfinite(float(d)) and float(d) > 0.0]
        if not sample_densities:
            sample_densities = [float(d) for _name, _m, _v, d in rows if math.isfinite(float(d)) and float(d) > 0.0]
    else:
        sample_densities = [float(d) for _name, _m, _v, d in rows if math.isfinite(float(d)) and float(d) > 0.0]
    if not sample_densities:
        return 1.0, 1.0, True
    log_central = median(math.log(d) for d in sample_densities)
    log_pref = math.log(max(float(reference_density), 1.0e-20)) - log_central
    preferred = math.exp(min(max(log_pref, math.log(1.0e-20)), math.log(1.0e20)))
    lo, hi = max(float(lower), 1.0e-20), min(float(upper), 1.0e20)
    if lower <= upper and hi >= 1.0e-20 and lo <= 1.0e20:
        multiplier = min(max(preferred, lo * 1.001), hi / 1.001)
        if not lo <= multiplier <= hi:
            multiplier = math.sqrt(lo * hi)
        return multiplier, preferred, True
    return preferred, preferred, False


def equivalent_sphere_inertia(mass_kg, volume_m3):
    """Estimate isotropic scalar inertia I = (2/5) m r^2 from proxy volume."""
    mass_kg = float(mass_kg)
    volume_m3 = float(volume_m3)
    if not (math.isfinite(mass_kg) and mass_kg > 0.0 and math.isfinite(volume_m3) and volume_m3 > 0.0):
        return 0.0
    radius = max(PMX_EQUIV_RADIUS_MIN_M, (3.0 * volume_m3 / (4.0 * math.pi)) ** (1.0 / 3.0))
    return 0.4 * mass_kg * (radius ** 2)


def effective_reduced_mass_inertia(body_a, body_b):
    """Compute reduced (m_eff, I_eff) for endpoint tuples (is_dynamic, mass_kg, volume_m3)."""
    def inv_pair(body):
        is_dynamic, mass_kg, volume_m3 = body
        if not is_dynamic:
            return 0.0, 0.0
        mass_kg = float(mass_kg)
        inertia = equivalent_sphere_inertia(mass_kg, volume_m3)
        if mass_kg <= 0.0 or inertia <= 0.0:
            return 0.0, 0.0
        return 1.0 / mass_kg, 1.0 / inertia

    inv_ma, inv_Ia = inv_pair(body_a)
    inv_mb, inv_Ib = inv_pair(body_b)
    inv_m_sum = inv_ma + inv_mb
    inv_I_sum = inv_Ia + inv_Ib
    if inv_m_sum <= 0.0 or inv_I_sum <= 0.0:
        return 0.0, 0.0
    return 1.0 / inv_m_sum, 1.0 / inv_I_sum


def bullet_damping_gamma(alpha):
    """Convert Bullet 2.75 damping factor alpha in [0, 1) to gamma = -ln(1 - alpha)."""
    value = float(alpha)
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    clamped = min(value, PMX_DAMPING_ALPHA_MAX)
    return -math.log(1.0 - clamped)


def convert_pmx_springs_and_damping(
    raw_lin,
    raw_ang,
    mass_multiplier,
    import_scale,
    body_a,
    body_b,
    damping_alpha_a=(0.0, 0.0),
    damping_alpha_b=(0.0, 0.0),
    *,
    omega_max=PMX_MAX_STABLE_OMEGA_RAD_S,
):
    """Convert PMX spring & Bullet damping parameters to SI units with stability clamping."""
    mu = float(mass_multiplier)
    if not math.isfinite(mu) or mu < 0.0:
        raise ValueError('mass_multiplier must be finite and nonnegative')
    scale = float(import_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        scale = MMD_DEFAULT_IMPORT_SCALE

    m_eff, I_eff = effective_reduced_mass_inertia(body_a, body_b)
    if m_eff <= 0.0 or I_eff <= 0.0:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0

    k_lin_max = (float(omega_max) ** 2) * m_eff
    k_ang_max = (float(omega_max) ** 2) * I_eff
    clamped_count = 0

    lin_springs = []
    for v in raw_lin:
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0 or mu == 0.0:
            k = k_lin_max if (math.isinf(fv) and fv > 0.0 and mu > 0.0) else 0.0
            if k == k_lin_max and k > 0.0:
                clamped_count += 1
        else:
            k = fv * mu
            if not math.isfinite(k) or k > k_lin_max:
                k = k_lin_max
                clamped_count += 1
        lin_springs.append(k)

    ang_springs = []
    scale2 = scale * scale
    for v in raw_ang:
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0 or mu == 0.0:
            k = k_ang_max if (math.isinf(fv) and fv > 0.0 and mu > 0.0) else 0.0
            if k == k_ang_max and k > 0.0:
                clamped_count += 1
        else:
            k = fv * mu * scale2
            if not math.isfinite(k) or k > k_ang_max:
                k = k_ang_max
                clamped_count += 1
        ang_springs.append(k)

    dyn_b = bool(body_b[0])
    alpha_lin, alpha_ang = damping_alpha_b if dyn_b else damping_alpha_a
    gamma_lin = bullet_damping_gamma(alpha_lin)
    gamma_ang = bullet_damping_gamma(alpha_ang)
    lin_damping = [gamma_lin * m_eff] * 3
    ang_damping = [gamma_ang * I_eff] * 3
    return lin_springs, ang_springs, lin_damping, ang_damping, clamped_count


def _pmx_euler_angle(value, label):
    """Match Bullet's signed angular limits without wrapping Blender's float32 pi."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{label}: expected a finite rotation angle')
    if abs(value) <= math.pi:
        return value
    # Blender stores 180 degrees as 3.141592741... radians.
    if abs(value) <= math.pi + 1e-7:
        return math.copysign(math.pi, value)
    angle = math.fmod(value, math.tau)
    if angle > math.pi:
        return angle - math.tau
    if angle < -math.pi:
        return angle + math.tau
    return angle


def _pmx_rotation_axis(rule, label):
    """Convert only the exported axis. Keep authored limits for the inline editor."""
    if not isinstance(rule, dict):
        raise ValueError(f'{label}: invalid rotation axis')
    mode = rule.get('mode')
    if mode == 'free' and set(rule) == {'mode'}:
        return rule
    if mode == 'locked' and set(rule) == {'mode', 'value'}:
        return {'mode': 'locked', 'value': _pmx_euler_angle(rule['value'], label)}
    if mode != 'limited' or set(rule) != {'mode', 'lower', 'upper'}:
        raise ValueError(f'{label}: invalid rotation limits')
    lo = _pmx_euler_angle(rule['lower'], label)
    hi = _pmx_euler_angle(rule['upper'], label)
    if rule['lower'] >= rule['upper']:
        raise ValueError(f'{label}: lower must be less than upper')
    # Bullet 6-DOF uses reversed normalized bounds to disable the limit.
    if lo > hi:
        return {'mode': 'free'}
    if lo == hi:
        return {'mode': 'locked', 'value': lo}
    return {'mode': 'limited', 'lower': lo, 'upper': hi}


def normalize_pmx_joint_record(row):
    """Prepare an export copy with solver-safe Euler angles and damping vectors."""
    if not isinstance(row, dict):
        raise ValueError('joint record must be a dict')
    normalized = dict(row)
    rotation = row.get('rotation')
    if not isinstance(rotation, dict) or set(rotation) != {'x', 'y', 'z'}:
        raise ValueError(f"joint {row.get('joint_uuid', '?')} invalid rotation")
    normalized['rotation'] = {
        axis: _pmx_rotation_axis(rule, f"joint {row.get('joint_uuid', '?')} rotation.{axis}")
        for axis, rule in rotation.items()
    }
    for key in _PMX_DAMPING_FIELDS:
        if key not in normalized or normalized[key] is None:
            normalized[key] = [0.0, 0.0, 0.0]
            continue
        values = normalized[key]
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError(f"joint {normalized.get('joint_uuid', '?')} invalid {key}")
        out = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"joint {normalized.get('joint_uuid', '?')} invalid {key}")
            fval = float(value)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"joint {normalized.get('joint_uuid', '?')} invalid {key}")
            out.append(fval)
        normalized[key] = out
    return normalized


def _body_pair(row):
    return frozenset((row['body_a_uuid'], row['body_b_uuid']))


def _read_rows(raw):
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError('expected a list')
    return rows


@lru_cache(maxsize=16)
def _index_body_pairs(raw):
    return frozenset(_body_pair(row) for row in _read_rows(raw))


@lru_cache(maxsize=16)
def _joint_body_edges(raw):
    """Cached (body_a, body_b) edges; timer/status queries must not reparse JSON."""
    try:
        rows = _read_rows(raw)
    except (KeyError, TypeError, ValueError):
        return ()
    edges = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        a = row.get('body_a_uuid')
        b = row.get('body_b_uuid')
        if a and b and a != b:
            edges.append((a, b))
    return tuple(edges)


def parent_joint_pairs(arm):
    """Index the stored endpoints without keeping any Blender RNA alive."""
    raw = arm.get('s1_mmd_joints_v1')
    if isinstance(raw, str):
        try:
            return _index_body_pairs(raw)
        except (KeyError, TypeError, ValueError):
            pass  # Export reports invalid records when the armature uses MMD.
    return frozenset()


def parent_joint_pair(bone, pairs):
    """Return the stored endpoint pair for this exact hierarchy edge, if any."""
    if not pairs or bone is None or bone.parent is None:
        return None
    child = bone.s1_bone_physics.body_uuid
    parent = bone.parent.s1_bone_physics.body_uuid
    if child and parent and child != parent:
        pair = frozenset((child, parent))
        if pair in pairs:
            return pair
    return None


def _mmd_endpoint(bone, enabled_names=None):
    settings = bone.s1_bone_physics
    enabled = settings.enabled if enabled_names is None else bone.name in enabled_names
    return bool(enabled and settings.proxy
                and getattr(settings, 'joint_control_mode', 'NATIVE') == 'MMD')


def effective_parent_joint_pair(bone, pairs, *, enabled_names=None):
    """Return the PMX-owned hierarchy edge, including a manually disabled edge.

    Disabling the imported connection leaves the edge disconnected until the
    author switches modes or re-enables the connection.
    """
    pair = parent_joint_pair(bone, pairs)
    if pair is not None and _mmd_endpoint(bone, enabled_names) and _mmd_endpoint(bone.parent, enabled_names):
        return pair
    return None


def active_pmx_connected_bodies(arm, *, enabled_names=None):
    """Return body_uuids constrained by at least one active valid PMX joint."""
    if arm is None:
        return frozenset()
    raw = arm.get('s1_mmd_joints_v1')
    if not isinstance(raw, str):
        return frozenset()
    edges = _joint_body_edges(raw)
    if not edges:
        return frozenset()
    endpoints = {}
    for bone in arm.data.bones:
        settings = bone.s1_bone_physics
        enabled = settings.enabled if enabled_names is None else bone.name in enabled_names
        if (enabled and getattr(settings, 'joint_control_mode', 'NATIVE') == 'MMD'
                and settings.physical_model == 'RIGID' and settings.proxy
                and settings.body_uuid):
            endpoints[settings.body_uuid] = (bone, settings)
    if len(endpoints) < 2:
        return frozenset()

    # Only disabled child settings need the authored hierarchy-edge lookup.
    # A parent can still own a PMX edge even when it is not a rigid endpoint.
    disabled_pairs = set()
    pairs = parent_joint_pairs(arm)
    for bone, settings in endpoints.values():
        if not settings.pmx_parent_joint_enabled:
            pair = effective_parent_joint_pair(bone, pairs, enabled_names=enabled_names)
            if pair is not None:
                disabled_pairs.add(pair)

    connected = set()
    for a, b in edges:
        if a in endpoints and b in endpoints and (not disabled_pairs or frozenset((a, b)) not in disabled_pairs):
            connected.add(a)
            connected.add(b)
    return frozenset(connected)


def has_active_pmx_joint(bone, arm, *, enabled_names=None, active_bodies=None):
    """True if this MMD bone has an active valid PMX joint constraint."""
    if bone is None:
        return False
    settings = bone.s1_bone_physics
    if not (_mmd_endpoint(bone, enabled_names) and settings.physical_model == 'RIGID'):
        return False
    if not getattr(settings, 'pmx_parent_joint_enabled', True):
        return False
    body_uuid = settings.body_uuid
    if not body_uuid:
        return False
    if active_bodies is None:
        active_bodies = active_pmx_connected_bodies(arm, enabled_names=enabled_names)
    return body_uuid in active_bodies


def suppresses_native_hierarchy_joint(bone, pairs, arm=None, *, enabled_names=None, active_bodies=None):
    """True when a PMX joint owns the parent edge or already constrains this bone."""
    if effective_parent_joint_pair(bone, pairs, enabled_names=enabled_names) is not None:
        return True
    if active_bodies is not None or arm is not None:
        return has_active_pmx_joint(bone, arm, enabled_names=enabled_names, active_bodies=active_bodies)
    return False


def suppresses_enabled_hierarchy_joint(child, parent, body, pairs, active_bodies):
    # The caller already validated that both settings are enabled.
    if not body or not (pairs or body in active_bodies):
        return False
    if getattr(child, 'joint_control_mode', 'NATIVE') != 'MMD' or not child.proxy:
        return False
    if (body in active_bodies and child.physical_model == 'RIGID'
            and child.pmx_parent_joint_enabled):
        return True
    if not pairs:
        return False
    parent_body = parent.body_uuid
    return bool(parent_body and parent_body != body
                and frozenset((body, parent_body)) in pairs
                and getattr(parent, 'joint_control_mode', 'NATIVE') == 'MMD' and parent.proxy)


def encode(context, bindings):
    owners = {row['body_uuid']: row['armature_uuid'] for row in bindings}
    active_arms = set(owners.values())
    joints = []
    adjusted_axes = 0
    identities = set()
    for arm in context.scene.objects:
        if arm.type != 'ARMATURE' or arm.s1_armature_uuid not in active_arms:
            continue
        raw = arm.get('s1_mmd_joints_v1')
        if raw is None:
            continue
        endpoints = {
            bone.s1_bone_physics.body_uuid: bone
            for bone in arm.data.bones if _mmd_endpoint(bone)
            and owners.get(bone.s1_bone_physics.body_uuid) == arm.s1_armature_uuid
        }
        if len(endpoints) < 2:
            continue
        try:
            rows = _read_rows(raw)
            pairs = parent_joint_pairs(arm)
            disabled_pairs = set()
            for bone in endpoints.values():
                if not bone.s1_bone_physics.pmx_parent_joint_enabled:
                    pair = effective_parent_joint_pair(bone, pairs)
                    if pair is not None:
                        disabled_pairs.add(pair)
            for row in rows:
                pair = _body_pair(row)
                if not pair.issubset(endpoints) or pair in disabled_pairs:
                    continue
                if len(pair) != 2:
                    raise ValueError(f"joint {row['joint_uuid']} requires two distinct bodies")
                if any(endpoints[body].s1_bone_physics.physical_model != 'RIGID' for body in pair):
                    raise ValueError(f"joint {row['joint_uuid']} requires two rigid proxy bodies")
                if row['joint_uuid'] in identities:
                    raise ValueError(f"duplicate joint {row['joint_uuid']}")
                identities.add(row['joint_uuid'])
                exported = normalize_pmx_joint_record(row)
                adjusted_axes += sum(exported['rotation'][axis] != row['rotation'][axis] for axis in 'xyz')
                joints.append(exported)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'{arm.name}: invalid PMX joint records ({error})') from error
    if adjusted_axes:
        print(f"[PPF encode] PMX: normalized {adjusted_axes} rotation axes for export (Bullet 6-DOF)")
    return sorted(joints, key=lambda row: row['joint_uuid'])
