//! MONKEY (perf 1115): the per-optimisation kill switches. Each `WOW_PERF_<NAME>` env var defaults
//! ON (the fast path); `WOW_PERF_<NAME>=0` restores the previous behaviour exactly.

/// Whether the named switch is on: anything but `0` / `false` / `off` (case-insensitive).
pub fn enabled(var: &str) -> bool {
    match std::env::var(var) {
        Ok(v) => {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}
