//! MONKEY (water flow): authored river and sea current, read from the vanilla MCLQ `SWFlowv` slots.
//!
//! The file contract is the MCLQ flow-slot contract (Noggit Cinder, v1 2026-11-08). Every 1.12 MCLQ
//! block ends with `u32 n_flowvs` and two 40-byte `SWFlowv` slots that no Blizzard tile uses
//! (`n_flowvs == 0`, the slots FLT_MAX junk). A flow-aware editor writes up to two flow points per
//! chunk there, the same in every MCLQ layer of the chunk:
//!
//! ```text
//! u32 n_flowvs                      // 0, 1 or 2: the ONLY validity flag
//! SWFlowv { f32 pos[3]              // centre, WoW world coords (x north, y west, z up)
//!           f32 radius              // yards, > 0
//!           f32 dir[3]              // unit, horizontal
//!           f32 velocity            // yd/s, 0..8
//!           f32 amplitude           // turbulence 0..1
//!           f32 frequency } x2      // reserved
//! ```
//!
//! The field (the contract's "Meaning"): each liquid vertex takes the flow points of its own chunk
//! and its 8 neighbours, `w = max(0, 1 - d/r)^2`, `flow = Σ w·dir·vel / Σ w`, `turb = Σ w·amp / Σ w`,
//! zero where no point reaches. [`evaluate_flow`] is that formula; which points a vertex sees is the
//! caller's (`benilla_world::liquid::flow`).

/// Bytes of the flow tail of one MCLQ block: `u32 n_flowvs` + 2 × 40-byte `SWFlowv`.
pub const MCLQ_FLOW_BYTES: usize = 4 + 2 * FLOWV_BYTES;
/// One `SWFlowv` slot on disk: ten little-endian `f32`s.
const FLOWV_BYTES: usize = 40;
/// The contract's velocity range, yd/s.
pub const FLOW_MAX_VELOCITY: f32 = 8.0;
/// A slot whose centre lies past this is junk (FLT_MAX on stock tiles is far past it).
const FLOW_MAX_COORD: f32 = 1.0e6;

/// One authored flow point, validated. Coordinates are WoW world yards (x north, y west).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowPoint {
    /// Centre, WoW world coords; `pos[2]` is unused by the field (distances are horizontal).
    pub pos: [f32; 3],
    /// Influence radius in yards, > 0.
    pub radius: f32,
    /// Unit horizontal direction in WoW world coords (renormalised on load).
    pub dir: [f32; 2],
    /// Surface drift speed, yd/s, clamped to `0..=8`.
    pub velocity: f32,
    /// Turbulence, clamped to `0..=1`.
    pub amplitude: f32,
}

impl FlowPoint {
    /// The contract's weight of this point at a horizontal WoW position.
    pub fn weight_at(&self, wow_xy: [f32; 2]) -> f32 {
        let dx = wow_xy[0] - self.pos[0];
        let dy = wow_xy[1] - self.pos[1];
        let d = (dx * dx + dy * dy).sqrt();
        let w = (1.0 - d / self.radius).max(0.0);
        w * w
    }
}

/// Decode the flow tail of one MCLQ block (the [`MCLQ_FLOW_BYTES`] after the cell flags). Returns
/// no points for a short tail, `n_flowvs` 0 or above 2, and drops each slot the contract rejects:
/// any non-finite value, `radius <= 0`, a horizontal direction shorter than 0.01, a centre past
/// 1e6 yd. Stock Blizzard tiles therefore yield nothing.
pub fn parse_mclq_flow(tail: &[u8]) -> Vec<FlowPoint> {
    if tail.len() < MCLQ_FLOW_BYTES {
        return Vec::new();
    }
    let n = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    if n == 0 || n > 2 {
        return Vec::new();
    }
    let f = |o: usize| f32::from_le_bytes([tail[o], tail[o + 1], tail[o + 2], tail[o + 3]]);
    let mut out = Vec::with_capacity(n as usize);
    for slot in 0..n as usize {
        let base = 4 + slot * FLOWV_BYTES;
        let v: [f32; 10] = std::array::from_fn(|i| f(base + i * 4));
        if v.iter().any(|x| !x.is_finite()) {
            continue;
        }
        let [px, py, pz, radius, dx, dy, dz, velocity, amplitude, _frequency] = v;
        if radius <= 0.0 || px.abs() > FLOW_MAX_COORD || py.abs() > FLOW_MAX_COORD
            || pz.abs() > FLOW_MAX_COORD
        {
            continue;
        }
        // The contract's |dir| test is on the stored vector; the field only uses its horizontal
        // part (dir[2] = 0 by contract), so a vertical-only junk vector is refused as well.
        if (dx * dx + dy * dy + dz * dz).sqrt() < 0.01 {
            continue;
        }
        let h = (dx * dx + dy * dy).sqrt();
        if h < 0.01 {
            continue;
        }
        out.push(FlowPoint {
            pos: [px, py, pz],
            radius,
            dir: [dx / h, dy / h],
            velocity: velocity.clamp(0.0, FLOW_MAX_VELOCITY),
            amplitude: amplitude.clamp(0.0, 1.0),
        });
    }
    out
}

/// The contract's flow at a horizontal WoW position over the given points: `(velocity in yd/s as
/// WoW (x, y), turbulence)`; zero where no point reaches.
pub fn evaluate_flow<'a>(
    points: impl IntoIterator<Item = &'a FlowPoint>,
    wow_xy: [f32; 2],
) -> ([f32; 2], f32) {
    let mut sum_w = 0.0f32;
    let mut flow = [0.0f32; 2];
    let mut turb = 0.0f32;
    for p in points {
        let w = p.weight_at(wow_xy);
        if w <= 0.0 {
            continue;
        }
        sum_w += w;
        flow[0] += w * p.dir[0] * p.velocity;
        flow[1] += w * p.dir[1] * p.velocity;
        turb += w * p.amplitude;
    }
    if sum_w <= 0.0 {
        return ([0.0, 0.0], 0.0);
    }
    ([flow[0] / sum_w, flow[1] / sum_w], turb / sum_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(pos: [f32; 3], radius: f32, dir: [f32; 3], vel: f32, amp: f32, freq: f32) -> Vec<u8> {
        let mut v = Vec::new();
        for x in pos.iter().chain([radius].iter()).chain(dir.iter()).chain([vel, amp, freq].iter())
        {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    fn junk() -> Vec<u8> {
        f32::MAX.to_le_bytes().repeat(10)
    }

    fn tail(n: u32, a: Vec<u8>, b: Vec<u8>) -> Vec<u8> {
        let mut v = n.to_le_bytes().to_vec();
        v.extend(a);
        v.extend(b);
        assert_eq!(v.len(), MCLQ_FLOW_BYTES);
        v
    }

    #[test]
    fn a_stock_tile_has_no_flow() {
        // n_flowvs = 0 and FLT_MAX junk in both slots, as every Blizzard MCLQ block.
        assert!(parse_mclq_flow(&tail(0, junk(), junk())).is_empty());
        // A count claiming junk slots still yields nothing: FLT_MAX centres are past 1e6.
        assert!(parse_mclq_flow(&tail(2, junk(), junk())).is_empty());
        // A short tail (a truncated block) is no flow, not a panic.
        assert!(parse_mclq_flow(&[1, 0, 0]).is_empty());
        // A count above 2 is corrupt.
        let good = slot([1.0, 2.0, 3.0], 10.0, [1.0, 0.0, 0.0], 2.0, 0.5, 0.0);
        assert!(parse_mclq_flow(&tail(3, good.clone(), good)).is_empty());
    }

    #[test]
    fn authored_slots_parse_and_unused_slots_are_ignored() {
        let a = slot([-9500.0, -430.0, 57.0], 20.0, [0.0, 3.0, 0.0], 2.5, 0.4, 0.0);
        // n = 1: the second slot is ignored even when it holds a valid-looking point.
        let b = slot([0.0, 0.0, 0.0], 5.0, [1.0, 0.0, 0.0], 1.0, 0.0, 0.0);
        let pts = parse_mclq_flow(&tail(1, a.clone(), b.clone()));
        assert_eq!(pts.len(), 1);
        let p = pts[0];
        assert_eq!(p.pos, [-9500.0, -430.0, 57.0]);
        assert_eq!(p.radius, 20.0);
        assert_eq!(p.dir, [0.0, 1.0], "direction renormalised");
        assert_eq!(p.velocity, 2.5);
        assert_eq!(p.amplitude, 0.4);
        assert_eq!(parse_mclq_flow(&tail(2, a, b)).len(), 2);
    }

    #[test]
    fn invalid_slots_are_dropped_one_by_one() {
        let good = slot([10.0, 10.0, 0.0], 8.0, [1.0, 0.0, 0.0], 3.0, 0.2, 0.0);
        for bad in [
            slot([f32::NAN, 0.0, 0.0], 8.0, [1.0, 0.0, 0.0], 3.0, 0.2, 0.0),
            slot([0.0, 0.0, 0.0], 0.0, [1.0, 0.0, 0.0], 3.0, 0.2, 0.0),
            slot([0.0, 0.0, 0.0], -4.0, [1.0, 0.0, 0.0], 3.0, 0.2, 0.0),
            slot([0.0, 0.0, 0.0], 8.0, [0.001, 0.0, 0.0], 3.0, 0.2, 0.0),
            slot([2.0e6, 0.0, 0.0], 8.0, [1.0, 0.0, 0.0], 3.0, 0.2, 0.0),
            slot([0.0, 0.0, 0.0], 8.0, [1.0, 0.0, 0.0], f32::INFINITY, 0.2, 0.0),
            junk(),
        ] {
            let pts = parse_mclq_flow(&tail(2, bad, good.clone()));
            assert_eq!(pts.len(), 1, "the bad slot is dropped, the good one kept");
            assert_eq!(pts[0].pos, [10.0, 10.0, 0.0]);
        }
        // Out-of-range speed and turbulence clamp to the contract.
        let hot = slot([0.0, 0.0, 0.0], 8.0, [0.0, -2.0, 0.0], 30.0, 4.0, 0.0);
        let p = parse_mclq_flow(&tail(1, hot, junk()))[0];
        assert_eq!((p.velocity, p.amplitude, p.dir), (8.0, 1.0, [0.0, -1.0]));
    }

    #[test]
    fn the_field_follows_the_contract_formula() {
        let a = FlowPoint {
            pos: [0.0, 0.0, 0.0],
            radius: 10.0,
            dir: [1.0, 0.0],
            velocity: 2.0,
            amplitude: 1.0,
        };
        let b = FlowPoint {
            pos: [10.0, 0.0, 0.0],
            radius: 10.0,
            dir: [0.0, 1.0],
            velocity: 4.0,
            amplitude: 0.0,
        };
        // Beyond every radius: still water.
        assert_eq!(evaluate_flow([&a, &b], [50.0, 50.0]), ([0.0, 0.0], 0.0));
        // On a's centre b's weight is 0 (d == r): a alone.
        assert_eq!(evaluate_flow([&a, &b], [0.0, 0.0]), ([2.0, 0.0], 1.0));
        // Midway: equal weights, the average.
        let (f, t) = evaluate_flow([&a, &b], [5.0, 0.0]);
        assert!((f[0] - 1.0).abs() < 1e-6 && (f[1] - 2.0).abs() < 1e-6 && (t - 0.5).abs() < 1e-6);
    }
}
