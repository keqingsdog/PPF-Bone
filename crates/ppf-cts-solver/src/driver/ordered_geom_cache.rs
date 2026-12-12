// Host-only scheduling policy for the Bone ordered contact geometry cache.
// Read once per solver process. It never selects a friction/material model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PointMode {
    Original,
    Empty,
    Cache,
    Barrier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EdgeMode {
    Original,
    Nowait,
    Pairs,
    Fused,
    Takeover,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PointOptions {
    pub mode: PointMode,
    pub takeover: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Options {
    pub pf: PointOptions,
    pub pe: PointOptions,
    pub ee: EdgeMode,
    pub linked: bool,
}

const KEYS: [&str; 7] = [
    "PPF_CPU_POINT_PAIR_CACHE",
    "PPF_CPU_POINT_PAIR_CACHE_BARRIER",
    "PPF_CPU_ORDERED_POINT_PROBE",
    "PPF_CPU_SHELL_EE_ORDERED_PROBE",
    "PPF_CPU_SHELL_EE_PAIR_CACHE",
    "PPF_CPU_SHELL_EE_FUSED_PAIRS",
    "PPF_CPU_ORDERED_PROBE_TAKEOVER",
];

fn resolve(get: impl Fn(&str) -> Option<String>, windows: bool) -> Options {
    use EdgeMode as E;
    use PointMode as P;
    let master = get("PPF_BONE_CPU_ORDERED_GEOM_CACHE");
    let off = Options {
        pf: PointOptions {
            mode: P::Original,
            takeover: false,
        },
        pe: PointOptions {
            mode: P::Original,
            takeover: false,
        },
        ee: E::Original,
        linked: false,
    };
    if master.as_deref().is_some_and(|v| v != "1") {
        return off;
    }
    let legacy = KEYS.iter().any(|name| get(name).is_some());
    let mut options = off;
    if !legacy && (windows || master.as_deref() == Some("1")) {
        options.pf = PointOptions {
            mode: P::Cache,
            takeover: true,
        };
        options.pe = PointOptions {
            mode: P::Barrier,
            takeover: true,
        };
        options.ee = E::Takeover;
        options.linked = true;
    }
    if legacy {
        let enabled = |name| get(name).as_deref() == Some("1");
        let for_family = |name, family| {
            get(name)
                .as_deref()
                .is_some_and(|v| v == family || v == "both")
        };
        let point = |family| {
            let mode = if for_family("PPF_CPU_POINT_PAIR_CACHE", family) {
                if for_family("PPF_CPU_POINT_PAIR_CACHE_BARRIER", family)
                    || enabled("PPF_CPU_POINT_PAIR_CACHE_BARRIER")
                {
                    P::Barrier
                } else {
                    P::Cache
                }
            } else if for_family("PPF_CPU_ORDERED_POINT_PROBE", family) {
                P::Empty
            } else {
                P::Original
            };
            PointOptions {
                mode,
                takeover: enabled("PPF_CPU_ORDERED_PROBE_TAKEOVER"),
            }
        };
        options.pf = point("pf");
        options.pe = point("pe");
        options.ee = if enabled("PPF_CPU_SHELL_EE_FUSED_PAIRS") {
            if enabled("PPF_CPU_ORDERED_PROBE_TAKEOVER") {
                E::Takeover
            } else {
                E::Fused
            }
        } else if enabled("PPF_CPU_SHELL_EE_PAIR_CACHE") {
            E::Pairs
        } else if enabled("PPF_CPU_SHELL_EE_ORDERED_PROBE") {
            E::Nowait
        } else {
            E::Original
        };
        options.linked = enabled("PPF_CPU_EE_LINKED_PAIR_CACHE");
    }
    let point = |v: &str| {
        let mode = match v {
            "empty" | "empty-only" => P::Empty,
            "cache" => P::Cache,
            "barrier" => P::Barrier,
            _ => P::Original,
        };
        PointOptions {
            mode,
            takeover: matches!(mode, P::Cache | P::Barrier),
        }
    };
    if let Some(v) = get("PPF_BONE_CPU_ORDERED_GEOM_PF") {
        options.pf = point(&v);
    }
    if let Some(v) = get("PPF_BONE_CPU_ORDERED_GEOM_PE") {
        options.pe = point(&v);
    }
    if let Some(v) = get("PPF_BONE_CPU_ORDERED_GEOM_EE") {
        options.ee = match v.as_str() {
            "nowait" | "empty-only" => E::Nowait,
            "pairs" => E::Pairs,
            "fused" => E::Fused,
            "takeover" => E::Takeover,
            _ => E::Original,
        };
    }
    if let Some(v) =
        get("PPF_BONE_CPU_ORDERED_GEOM_EE_LINKED").or_else(|| get("PPF_CPU_EE_LINKED_PAIR_CACHE"))
    {
        options.linked = v == "1";
    }
    options.linked &= matches!(options.ee, E::Pairs | E::Fused | E::Takeover);
    options
}

pub(super) fn options() -> &'static Options {
    static OPTIONS: std::sync::OnceLock<Options> = std::sync::OnceLock::new();
    OPTIONS.get_or_init(|| {
        let r = resolve(|k| std::env::var(k).ok(), cfg!(target_os = "windows"));
        if std::env::var_os("PPF_BONE_CPU_ORDERED_GEOM_TRACE").is_some_and(|v| v == "1") {
            eprintln!(
                "PPF_BONE_CPU_ORDERED_GEOM pf={:?} pe={:?} ee={:?} linked={}",
                r.pf.mode, r.pe.mode, r.ee, r.linked
            );
        }
        r
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn with(entries: &[(&str, &str)], windows: bool) -> Options {
        resolve(
            |key| {
                entries
                    .iter()
                    .find(|&&(candidate, _)| candidate == key)
                    .map(|&(_, v)| v.to_string())
            },
            windows,
        )
    }

    #[test]
    fn windows_selects_measured_mix_not_the_example() {
        let r = with(&[], true);
        assert_eq!(
            (r.pf.mode, r.pe.mode, r.ee, r.linked),
            (
                PointMode::Cache,
                PointMode::Barrier,
                EdgeMode::Takeover,
                true
            )
        );
        let r = with(&[], false);
        assert_eq!(
            (r.pf.mode, r.pe.mode, r.ee, r.linked),
            (
                PointMode::Original,
                PointMode::Original,
                EdgeMode::Original,
                false
            )
        );
    }

    #[test]
    fn master_off_wins_and_linked_is_meaningful_only_for_pair_modes() {
        let r = with(
            &[
                ("PPF_BONE_CPU_ORDERED_GEOM_CACHE", "0"),
                ("PPF_BONE_CPU_ORDERED_GEOM_EE", "takeover"),
            ],
            true,
        );
        assert_eq!(r.ee, EdgeMode::Original);
        let r = with(
            &[
                ("PPF_BONE_CPU_ORDERED_GEOM_EE", "nowait"),
                ("PPF_BONE_CPU_ORDERED_GEOM_EE_LINKED", "1"),
            ],
            true,
        );
        assert_eq!((r.ee, r.linked), (EdgeMode::Nowait, false));
    }

    #[test]
    fn mixed_modes_do_not_require_a_rebuild() {
        let r = with(
            &[
                ("PPF_BONE_CPU_ORDERED_GEOM_PF", "barrier"),
                ("PPF_BONE_CPU_ORDERED_GEOM_PE", "empty-only"),
                ("PPF_BONE_CPU_ORDERED_GEOM_EE", "fused"),
                ("PPF_BONE_CPU_ORDERED_GEOM_EE_LINKED", "0"),
            ],
            true,
        );
        assert_eq!(
            (r.pf.mode, r.pe.mode, r.ee, r.linked),
            (PointMode::Barrier, PointMode::Empty, EdgeMode::Fused, false)
        );
    }

    #[test]
    fn the_five_legacy_windows_flags_reproduce_the_default() {
        let r = with(
            &[
                ("PPF_CPU_POINT_PAIR_CACHE", "both"),
                ("PPF_CPU_POINT_PAIR_CACHE_BARRIER", "pe"),
                ("PPF_CPU_ORDERED_PROBE_TAKEOVER", "1"),
                ("PPF_CPU_SHELL_EE_FUSED_PAIRS", "1"),
                ("PPF_CPU_EE_LINKED_PAIR_CACHE", "1"),
            ],
            true,
        );
        assert_eq!(r, with(&[], true));
        let single = with(&[("PPF_CPU_POINT_PAIR_CACHE", "pf")], true);
        assert_eq!(
            (
                single.pf.mode,
                single.pf.takeover,
                single.pe.mode,
                single.ee
            ),
            (
                PointMode::Cache,
                false,
                PointMode::Original,
                EdgeMode::Original
            )
        );
    }
}
