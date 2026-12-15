//! Hand-placed copies of an object: scatter, paint and erase, as in a map
//! editor's foliage brush. Placements live on a [`crate::SceneObject`] and
//! become its instances.

use std::collections::HashMap;
use std::f32::consts::TAU;

use glam::{Vec2, Vec3};

/// One placed copy: where its base stands (world), its turn about the world
/// up axis (radians) and its size (1 = as loaded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub position: Vec3,
    pub yaw: f32,
    pub scale: f32,
}

/// How copies are placed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brush {
    /// Brush radius in world units.
    pub radius: f32,
    /// Smallest distance between two copies.
    pub spacing: f32,
    /// Random turn about the up axis.
    pub random_turn: bool,
    /// Random size, from..to.
    pub scale: [f32; 2],
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            radius: 20.0,
            spacing: 6.0,
            random_turn: true,
            scale: [0.8, 1.2],
        }
    }
}

/// Small, fast, deterministic random numbers (xorshift64*).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

impl Brush {
    fn placement(&self, position: Vec3, rng: &mut Rng) -> Placement {
        Placement {
            position,
            yaw: if self.random_turn {
                rng.range(0.0, TAU)
            } else {
                0.0
            },
            scale: rng.range(
                self.scale[0].min(self.scale[1]),
                self.scale[0].max(self.scale[1]),
            ),
        }
    }
}

/// Spreads `count` copies over the rectangle `min..max` (x, z) at height
/// `y`: one per cell of a grid, at a random spot in its cell, so they cover
/// the area evenly without lining up.
pub fn scatter(
    min: Vec2,
    max: Vec2,
    y: f32,
    count: usize,
    brush: &Brush,
    seed: u64,
) -> Vec<Placement> {
    let size = (max - min).max(Vec2::splat(1e-6));
    if count == 0 {
        return Vec::new();
    }
    let cell = (size.x * size.y / count as f32).sqrt();
    let cols = ((size.x / cell).ceil() as usize).max(1);
    let rows = count.div_ceil(cols).max(1);
    let (cw, ch) = (size.x / cols as f32, size.y / rows as f32);
    let mut rng = Rng::new(seed);
    // Cells in random order: a count below cols x rows leaves random holes.
    let mut cells: Vec<usize> = (0..cols * rows).collect();
    for i in (1..cells.len()).rev() {
        let j = (rng.unit() * (i + 1) as f32) as usize;
        cells.swap(i, j.min(i));
    }
    cells
        .into_iter()
        .take(count)
        .map(|c| {
            let (cx, cz) = ((c % cols) as f32, (c / cols) as f32);
            let x = min.x + (cx + rng.range(0.15, 0.85)) * cw;
            let z = min.y + (cz + rng.range(0.15, 0.85)) * ch;
            brush.placement(Vec3::new(x, y, z), &mut rng)
        })
        .collect()
}

/// Like [`scatter`], but a spot at `p` (x, z) is kept with the chance
/// `keep(p)` (0..1): woods with clearings and soft edges ([`woodland`]),
/// or any density map. Still `count` copies (fewer only if `keep` leaves
/// almost nothing), packed closer where they are kept.
pub fn scatter_where(
    min: Vec2,
    max: Vec2,
    y: f32,
    count: usize,
    brush: &Brush,
    seed: u64,
    keep: impl Fn(Vec2) -> f32,
) -> Vec<Placement> {
    let size = (max - min).max(Vec2::splat(1e-6));
    if count == 0 {
        return Vec::new();
    }
    // The share kept, from a coarse look at the map.
    const PROBE: usize = 64;
    let mut kept = 0.0;
    for i in 0..PROBE * PROBE {
        let t = Vec2::new((i % PROBE) as f32 + 0.5, (i / PROBE) as f32 + 0.5) / PROBE as f32;
        kept += keep(min + t * size).clamp(0.0, 1.0);
    }
    let share = (kept / (PROBE * PROBE) as f32).max(0.01);
    // Enough cells that the kept ones (with some to spare) hold `count`.
    let cells = ((count as f32 / share) * 1.2).ceil() as usize;
    let cell = (size.x * size.y / cells as f32).sqrt();
    let cols = ((size.x / cell).ceil() as usize).max(1);
    let rows = cells.div_ceil(cols).max(1);
    let (cw, ch) = (size.x / cols as f32, size.y / rows as f32);
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..cols * rows).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.unit() * (i + 1) as f32) as usize;
        order.swap(i, j.min(i));
    }
    let mut out = Vec::with_capacity(count);
    for c in order {
        if out.len() == count {
            break;
        }
        let (cx, cz) = ((c % cols) as f32, (c / cols) as f32);
        let x = min.x + (cx + rng.range(0.15, 0.85)) * cw;
        let z = min.y + (cz + rng.range(0.15, 0.85)) * ch;
        if rng.unit() < keep(Vec2::new(x, z)) {
            out.push(brush.placement(Vec3::new(x, y, z), &mut rng));
        }
    }
    out
}

/// A density map of woods with clearings and meadows for [`scatter_where`]:
/// smooth noise at two scales (patches of a few hundred metres, glades of
/// tens), about two thirds wooded, thinning out towards the edges.
pub fn woodland(seed: u32) -> impl Fn(Vec2) -> f32 {
    move |p: Vec2| {
        let wide = crate::synthetic::value_noise(p.x / 260.0, p.y / 260.0, seed);
        let glades = crate::synthetic::value_noise(p.x / 70.0, p.y / 70.0, seed ^ 0x51ed);
        let n = wide * 0.65 + glades * 0.35;
        let t = ((n - 0.38) / 0.12).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

/// Placements bucketed by position on the ground, for neighbour queries.
#[derive(Clone, Debug, Default)]
pub struct Grid {
    cell: f32,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl Grid {
    pub fn new(placements: &[Placement], cell: f32) -> Self {
        let mut g = Self {
            cell: cell.max(1e-3),
            cells: HashMap::new(),
        };
        for (i, p) in placements.iter().enumerate() {
            g.add(p.position, i as u32);
        }
        g
    }

    fn key(&self, p: Vec3) -> (i32, i32) {
        (
            (p.x / self.cell).floor() as i32,
            (p.z / self.cell).floor() as i32,
        )
    }

    fn add(&mut self, p: Vec3, index: u32) {
        let k = self.key(p);
        self.cells.entry(k).or_default().push(index);
    }

    /// True if a placement lies within `d` of `p` (on the ground plane).
    fn any_within(&self, placements: &[Placement], p: Vec3, d: f32) -> bool {
        let (kx, kz) = self.key(p);
        let reach = (d / self.cell).ceil() as i32;
        for x in kx - reach..=kx + reach {
            for z in kz - reach..=kz + reach {
                if let Some(list) = self.cells.get(&(x, z)) {
                    for &i in list {
                        let q = placements[i as usize].position;
                        if Vec2::new(q.x - p.x, q.z - p.z).length_squared() < d * d {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

/// Adds copies inside the brush circle around `center` (on the ground at
/// its height), at least `brush.spacing` from each other and from existing
/// ones; `attempts` random spots are tried. Returns how many were added.
pub fn paint(
    placements: &mut Vec<Placement>,
    grid: &mut Grid,
    center: Vec3,
    brush: &Brush,
    attempts: usize,
    rng: &mut Rng,
) -> usize {
    let before = placements.len();
    for _ in 0..attempts {
        // Uniform in the disc.
        let r = brush.radius * rng.unit().sqrt();
        let a = rng.range(0.0, TAU);
        let p = center + Vec3::new(r * a.cos(), 0.0, r * a.sin());
        if grid.any_within(placements, p, brush.spacing) {
            continue;
        }
        grid.add(p, placements.len() as u32);
        placements.push(brush.placement(p, rng));
    }
    placements.len() - before
}

/// Removes the copies within `radius` of `center` (on the ground plane).
/// Returns how many went.
pub fn erase(placements: &mut Vec<Placement>, center: Vec3, radius: f32) -> usize {
    let before = placements.len();
    placements
        .retain(|p| Vec2::new(p.position.x - center.x, p.position.z - center.z).length() > radius);
    before - placements.len()
}

/// Attempts per dab for a brush: about twice as many as could fit, so a
/// stroke (dabs half a radius apart) fills its path close to the spacing
/// limit in one pass; holding still fills the rest.
pub fn paint_attempts(brush: &Brush) -> usize {
    let fit = (brush.radius / brush.spacing.max(1e-3)).powi(2);
    (fit * 2.0).ceil().clamp(4.0, 4000.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_covers_the_area_evenly() {
        let brush = Brush::default();
        let p = scatter(
            Vec2::splat(-100.0),
            Vec2::splat(100.0),
            0.0,
            10_000,
            &brush,
            7,
        );
        assert_eq!(p.len(), 10_000);
        assert!(
            p.iter()
                .all(|p| p.position.x.abs() <= 100.0 && p.position.z.abs() <= 100.0)
        );
        // Every 50 x 50 quarter of a quadrant gets about its share.
        for (x, z) in [(-75.0, -75.0), (25.0, -25.0), (75.0, 75.0)] {
            let n = p
                .iter()
                .filter(|p| (p.position.x - x).abs() < 25.0 && (p.position.z - z).abs() < 25.0)
                .count();
            assert!((550..=700).contains(&n), "{n} in the square at {x}, {z}");
        }
        assert!(p.iter().all(|p| (0.8..=1.2).contains(&p.scale)));
        // Same seed, same forest.
        assert_eq!(
            p,
            scatter(
                Vec2::splat(-100.0),
                Vec2::splat(100.0),
                0.0,
                10_000,
                &brush,
                7
            )
        );
    }

    #[test]
    fn woodland_scatter_leaves_clearings_and_keeps_the_count() {
        let brush = Brush::default();
        let (min, max) = (Vec2::splat(-1000.0), Vec2::splat(1000.0));
        let keep = woodland(7);
        let p = scatter_where(min, max, 0.0, 20_000, &brush, 3, &keep);
        assert_eq!(p.len(), 20_000);
        // Open ground stays (nearly) empty, woods get the copies.
        let (mut open, mut wooded) = (0usize, 0usize);
        for p in &p {
            let k = keep(Vec2::new(p.position.x, p.position.z));
            assert!(k > 0.0, "a copy where nothing should grow");
            if k < 0.25 {
                open += 1;
            } else {
                wooded += 1;
            }
        }
        assert!(
            open * 20 < wooded,
            "{open} in the open, {wooded} in the woods"
        );
        // About two thirds wooded, a third open.
        let probe: Vec<f32> = (0..10_000)
            .map(|i| {
                keep(Vec2::new(
                    (i % 100) as f32 * 20.0 - 990.0,
                    (i / 100) as f32 * 20.0 - 990.0,
                ))
            })
            .collect();
        let share = probe.iter().filter(|&&k| k > 0.5).count() as f32 / probe.len() as f32;
        assert!((0.45..=0.85).contains(&share), "{share}");
    }

    #[test]
    fn paint_keeps_its_spacing_and_erase_clears_the_circle() {
        let brush = Brush {
            radius: 30.0,
            spacing: 5.0,
            ..Default::default()
        };
        let mut placements = Vec::new();
        let mut grid = Grid::new(&placements, brush.spacing);
        let mut rng = Rng::new(3);
        let mut added = 0;
        for _ in 0..40 {
            added += paint(&mut placements, &mut grid, Vec3::ZERO, &brush, 50, &mut rng);
        }
        assert_eq!(added, placements.len());
        // The disc holds at most about (30 / 2.5)^2 = 144 non-overlapping discs.
        assert!(
            (40..=150).contains(&placements.len()),
            "{}",
            placements.len()
        );
        for (i, a) in placements.iter().enumerate() {
            assert!(a.position.length() <= 30.0 + 1e-3);
            for b in &placements[i + 1..] {
                assert!((a.position - b.position).length() >= 5.0 - 1e-3);
            }
        }
        // Painting the same spot again adds little: it is full.
        let more = paint(&mut placements, &mut grid, Vec3::ZERO, &brush, 50, &mut rng);
        assert!(more <= 3, "{more}");
        let gone = erase(&mut placements, Vec3::new(10.0, 0.0, 0.0), 12.0);
        assert!(gone > 0);
        assert!(
            placements
                .iter()
                .all(|p| (p.position - Vec3::new(10.0, 0.0, 0.0)).length() > 12.0)
        );
    }
}
