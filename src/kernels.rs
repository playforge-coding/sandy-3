//! The simulation itself, as GPU compute kernels.
//!
//! Every kernel here is an ordinary looking Rust function with `#[cube]` on
//! it. [CubeCL](https://github.com/tracel-ai/cubecl) type checks each one
//! with the rest of the crate, so a slip in a rule is a build error pointing
//! at the line that caused it, and compiles it for whatever is going to run
//! it the first time it is launched: Metal's shading language on a Mac,
//! SPIR-V on Vulkan, WGSL elsewhere, CUDA on a build that asks for it. Nothing
//! here names any of those. A kernel takes slices and plain numbers, and the
//! host side in [`crate::sim`] launches it with a buffer for each slice.
//!
//! A kernel is a function, not a shader, so it can call other `#[cube]`
//! functions: the hash and the handful of questions [`movement`] asks about a
//! pair of cells are written once and shared. Two things a kernel cannot do
//! are return early and `continue`, so one stops with `terminate!()` and a
//! helper is written as one expression.
//!
//! # What runs when
//!
//! One tick is the wind first ([`swirl`], [`flow`], [`pressure`] a few times
//! over, [`project`]), then [`react`] once, then [`movement`] [`MOVE_PASSES`]
//! times. Reacting and moving are separate because they need the grid in
//! different shapes: a reaction reads a neighbourhood and rewrites a single
//! cell, while a move has to pick two cells up and put them down somewhere
//! else. Splitting them keeps each kernel to one job.
//!
//! # The wind is a fluid
//!
//! The wind is a velocity field, in grid cells per tick. The wind tool stamps
//! velocity into it, and every tick it is moved along by itself and squeezed
//! until it is incompressible, which is what turns a stamped puff into a gust
//! that travels across the world, spreads out where it meets a wall, and curls
//! into eddies at its edges. That is the same scheme sandspiel's wind uses, in
//! four small kernels: [`swirl`] keeps the eddies wound up, [`flow`] carries
//! the field along and lets it fade, [`pressure`] measures where it is piling
//! up and solves for the push that would stop that, and [`project`] applies
//! it. [`movement`] then reads the finished field to decide what gets shoved.
//!
//! The wind lives on its own grid, half the world's size each way, so one
//! wind cell covers a two-by-two block of grid cells. Air is smooth at that
//! scale and nothing is lost by it, and every pass over the wind is then a
//! quarter of the work it would be over the grid, which is most of what makes
//! a world of several million cells tick in time. A velocity is still measured
//! in grid cells per tick wherever it is read, so the numbers in the props
//! table and the constants below mean what they say.
//!
//! [`swirl`] and [`flow`] each read one buffer and write another, never the
//! same one, since each reads its neighbours: no invocation can see a
//! half-finished neighbour, so the result does not depend on the order the GPU
//! happens to schedule them in. The host bounces the two buffers back and
//! forth. [`pressure`] works in place instead, by only ever writing cells whose
//! neighbours it is not writing on the same pass, and [`project`] only reads
//! the cell it writes.
//!
//! A velocity is two numbers and a tint is four, and each field is a plain
//! slice of `f32` with a wind cell's numbers side by side in it: the wind at
//! cell `i` is at `2 * i` and `2 * i + 1`, and its tint is the four from
//! `4 * i`. That is also exactly how the drawing shader reads the same
//! buffers, as an array of `vec2` and one of `vec4`.
//!
//! # How movement avoids fighting itself
//!
//! A CPU falling-sand engine scans the grid bottom to top and moves one cell at
//! a time, which is exactly what a GPU cannot do. [`movement`] instead cuts the
//! grid into two-by-two blocks and gives one invocation the whole block: it
//! reads four cells and writes those same four, so two invocations never argue
//! over a cell and no locking is needed. The cut is shifted by one cell on
//! alternate passes, so a cell that sat at a block edge one pass sits in the
//! middle of one the next and nothing gets stuck on the seams. That is a
//! Margolus neighbourhood, and it is the usual way to run a cellular automaton
//! in parallel.
//!
//! A block can only move a cell as far as its own corner, so one pass moves
//! anything at most one cell. [`MOVE_PASSES`] passes per tick is what sets how
//! fast things fall.
//!
//! # The tables
//!
//! Neither kernel names a material. What sand and water *are* lives in two
//! tables the host uploads from [`crate::materials`]:
//!
//! - **props**, [`PROPS_STRIDE`] words per material: density, flags, packed
//!   colour, spread, draft, where the material's rules start in the rules
//!   table and how many there are, and its heat: the temperature it rests
//!   at, how hard it holds to that, and how well it conducts. [`movement`]
//!   reads it to decide what sinks through what, [`flow`] reads the draft to
//!   let a hot material push the air up, and [`react`] reads it to find the
//!   rules and to pass heat about.
//! - **rules**, [`RULE_STRIDE`] words per rule: actor, trigger, product, look,
//!   chance, and the temperatures between which it fires, grouped by actor so
//!   that one material's rules are one run of rows. [`react`] walks its
//!   material's run and no other, so a cell of a material with no rules,
//!   which is most of the world, is done after one read.
//!
//! So a new material is a new row in each table, and neither kernel changes.
//!
//! # Heat
//!
//! Every cell has a temperature, kept in its own word above the material,
//! the grain and the heading (see [`TEMP_SHIFT`]), so it travels with the
//! cell when [`movement`] swaps it about: a hot grain stays hot as it falls.
//! [`react`] is where the heat moves. Each tick a cell trades some heat with
//! each of its four neighbours, at a rate set by the worse conductor of the
//! two, and then pulls back towards its material's own temperature by as much
//! as that material holds to it. Both sides of a pair work the trade out the
//! same way from the same snapshot, so what one gains the other loses and
//! the trade itself conserves heat. Lava and fire make heat, by holding to a
//! temperature of their own, and everything that holds to none loses a
//! little of what it has to the world every tick (see [`LEAK_SHIFT`]), so a
//! rock that was heated cools off again however deep it is buried. A rule
//! can then ask for a temperature as well as a neighbour, or instead of
//! one, which is how water boils over lava and a crystal melts.

// Clippy reads a kernel as ordinary Rust and suggests library calls for
// things written out by hand, but a kernel can only use what CubeCL knows
// how to turn into a shader, and `mem::swap`, `is_multiple_of` and
// `div_ceil` are not among them.
#![allow(
    clippy::manual_swap,
    clippy::manual_is_multiple_of,
    clippy::manual_div_ceil
)]

use cubecl::prelude::*;

use crate::materials::{MAX_MATERIALS, MaterialInfo, Registry, Rule};

/// Words per material in the props table. A power of two, so the kernels reach
/// a material's row with a shift rather than a multiply.
pub const PROPS_STRIDE: usize = 8;

/// Words per rule in the reaction table.
pub const RULE_STRIDE: usize = 8;

/// The flag bits packed into a material's props word 1.
pub const FLAG_MOBILE: u32 = 1;
pub const FLAG_PASSABLE: u32 = 2;
pub const FLAG_LIQUID: u32 = 4;
pub const FLAG_WINDBORNE: u32 = 8;
/// Read by the renderer rather than by a kernel: a glowing cell is picked up by
/// the bloom pass.
pub const FLAG_GLOW: u32 = 16;
/// The air a tinting material sits in takes on its colour; see [`flow`].
pub const FLAG_TINT: u32 = 32;

/// Where a cell's temperature sits in its word: above the material in the
/// low byte, the grain in the next, and the heading in bit sixteen. It is
/// [`TEMP_BITS`] bits of kelvin, so the kernels never see a negative number,
/// and the three bits above it are spare.
pub const TEMP_SHIFT: u32 = 17;
pub const TEMP_BITS: u32 = 12;
/// The hottest a cell can be, in kelvin, and the mask for the bits that hold it.
pub const TEMP_MAX: u32 = (1 << TEMP_BITS) - 1;

/// The resting temperature a props row gives a material with none of its own,
/// which [`react`] reads as the world's ambient temperature.
pub const AMBIENT_TEMP: u32 = TEMP_MAX;
/// How slowly a cell that holds to no temperature drifts back to the
/// world's: each tick it closes one part in two to the power of this of the
/// gap between them, so a hot rock loses half its heat in about twelve
/// seconds. Without it heat in a body of rock or water could only spread,
/// thinner and wider, since the air at the surface was the one way out. It
/// stands for what a flat world cannot show, the heat a real rock sheds
/// from its faces. It is this gentle so that the sand lying on a lava pool
/// still gets hot enough to melt.
pub const LEAK_SHIFT: i32 = 10;
/// The dither that goes with it, so the rounding is fair over time.
const LEAK_MASK: u32 = (1 << LEAK_SHIFT) - 1;
/// The trigger in a rule row that needs no neighbour, which is one more than
/// any material id.
pub const NO_TRIGGER: u32 = 256;

/// The kelvin a cell word holds for a temperature in degrees Celsius. The
/// offset is a whole 273 rather than 273.15, so a cell painted at 20 reads
/// back as 20 and not as 19.85.
pub fn kelvin(celsius: f32) -> u32 {
    ((celsius.round() + 273.0).max(0.0) as u32).min(TEMP_MAX)
}

/// The degrees Celsius of a temperature in the kelvin a cell word holds.
pub fn celsius(kelvin: u32) -> f32 {
    kelvin as f32 - 273.0
}

/// A cell word's temperature, in the kelvin it holds. The kernels and the
/// host both ask this, of the same function.
#[cube]
pub fn cell_kelvin(word: u32) -> u32 {
    (word >> TEMP_SHIFT) & TEMP_MAX
}

/// What is left of a cell word without its temperature: the material, the
/// grain and the heading.
pub const BELOW_TEMP: u32 = (1 << TEMP_SHIFT) - 1;

/// The heading bit of a cell word: which way a liquid is running, set for
/// right. See `wants` below.
pub const HEADING: u32 = 1 << 16;

/// Word 7 of a material's props row: its resting temperature in the low
/// twelve bits, or [`AMBIENT_TEMP`] for the air's, its hold in the byte
/// above, and how well it conducts in the byte above that.
pub fn thermal_word(info: &MaterialInfo) -> u32 {
    let rest = info
        .temperature
        .map_or(AMBIENT_TEMP, |c| kelvin(c as f32).min(TEMP_MAX - 1));
    rest | (info.hold as u32) << 12 | (info.conduct as u32) << 20
}

/// How many [`movement`] passes make up one tick. Each pass moves a cell at most
/// one place, so this is roughly how many cells a grain falls per tick. An odd
/// number means the pair of grid buffers ends a tick the way it started, once
/// [`react`]'s own pass is counted, so the live grid is always the same buffer
/// between ticks.
pub const MOVE_PASSES: usize = 3;

/// How many sweeps of [`pressure`] go into making the wind incompressible each
/// tick, each sweep being a pass over the red cells and then one over the
/// black. More is more exact; the solve starts from the previous tick's answer,
/// so a few sweeps a tick catch up over a handful of ticks. One sweep is worth
/// about two of the plain Jacobi steps it replaced, and each half of it is
/// over half the cells, so ten sweeps converge like twenty of those at half
/// the cost.
pub const PRESSURE_SWEEPS: usize = 10;

/// How much of the last tick's pressure the solve starts from. All of it would
/// be the best guess while a gust blows, but the solve is far too slow to
/// forget the broad shape of a pressure once the gust that made it has gone,
/// and a stale pressure keeps pushing the air about for good. Starting from
/// most of it keeps the guess useful and lets the rest fade in a few ticks.
pub const PRESSURE_CARRY: f32 = 0.9;

/// The fastest the wind blows, in cells per tick. [`gust`] clamps to this, so a
/// flick of the tool is a strong gust rather than a hurricane.
pub const WIND_MAX: f32 = 6.0;

/// What is left of the wind after a tick. [`flow`] multiplies by this. It is
/// close to one because the grid loses plenty on its own: a gust dies away over
/// a few seconds rather than blowing for ever.
pub const WIND_DECAY: f32 = 0.995;

/// How hard [`swirl`] winds the eddies up each tick, in cells per tick of push
/// per unit of spin. Enough to keep a gust curling; too much and every breath
/// of air knots itself into a whirlwind.
pub const SWIRL: f32 = 0.2;

/// How much of its tint the air keeps from one tick to the next, so a stain
/// carried off by a gust fades out over a couple of seconds. See [`flow`].
pub const TINT_FADE: f32 = 0.985;

/// How many threads of a kernel run together in one group, each way: what a
/// kernel that sweeps a whole grid is launched with, and what a smaller one
/// is. The host rounds a launch up to whole groups, and every kernel checks
/// its own place against the grid, which is what makes the rounding safe.
pub const GROUP_WIDE: u32 = 16;
pub const GROUP_SMALL: u32 = 8;

/// Peak strength of the prevailing breeze, in cells per tick. Kept well under
/// the speed a settled grain needs before it moves, so it leans a falling stream
/// of sand without disturbing anything that has landed.
pub const AMBIENT_MAX: f32 = 0.35;

/// How fast the prevailing breeze swings, in radians per tick. A full
/// reverse-and-back takes `2 * PI` over this, which is about twenty seconds.
pub const AMBIENT_RATE: f32 = 0.0026;

/// The props table the kernels index, in material id order.
///
/// The table always has a row for every id a cell could hold, whether or not a
/// material has claimed it yet, so that a plugin adding one later is a write
/// into the same buffer rather than a new buffer and new bind groups. An
/// unclaimed row is all zeros, and nothing in the world ever refers to one.
///
/// One extra row is appended at the end: the *wall* a block uses for a corner
/// that falls outside the world. It is neither mobile nor passable, so nothing
/// moves into it and nothing moves out, which is how the edge of the world holds
/// without either kernel checking for it.
pub fn props_table(registry: &Registry) -> Vec<u32> {
    let rules = sorted_rules(registry);
    let mut words = Vec::with_capacity((MAX_MATERIALS + 1) * PROPS_STRIDE);
    for (id, info) in registry.materials().iter().enumerate() {
        let mine = |rule: &&Rule| rule.actor as usize == id;
        let start = rules.iter().position(|rule| mine(&rule)).unwrap_or(0);
        let count = rules.iter().filter(mine).count();
        words.extend_from_slice(&props_row(info, start as u32, count as u32));
    }
    words.resize(MAX_MATERIALS * PROPS_STRIDE, 0);
    // The out-of-world wall. Heavy, and with no flags at all.
    let mut wall = [0u32; PROPS_STRIDE];
    wall[0] = 255;
    words.extend_from_slice(&wall);
    words
}

/// The rules in the order the rules table lays them out: grouped by actor, so
/// that a material's rules are one run of rows and its props row can say
/// where the run starts and how long it is. The sort is stable, so two rules
/// for one actor keep the order they were added in.
fn sorted_rules(registry: &Registry) -> Vec<Rule> {
    let mut rules = registry.rules().to_vec();
    rules.sort_by_key(|rule| rule.actor);
    rules
}

/// A material's row: its properties, and where its `count` rules start in
/// the rules table.
fn props_row(info: &MaterialInfo, start: u32, count: u32) -> [u32; PROPS_STRIDE] {
    let mut flags = 0;
    if info.mobile {
        flags |= FLAG_MOBILE;
    }
    if info.passable {
        flags |= FLAG_PASSABLE;
    }
    if info.liquid {
        flags |= FLAG_LIQUID;
    }
    if info.windborne {
        flags |= FLAG_WINDBORNE;
    }
    if info.glow {
        flags |= FLAG_GLOW;
    }
    if info.tint {
        flags |= FLAG_TINT;
    }
    let [r, g, b] = info.color;
    let color = r as u32 | (g as u32) << 8 | (b as u32) << 16 | (info.jitter as u32) << 24;
    let mut row = [0u32; PROPS_STRIDE];
    row[0] = info.density as u32;
    row[1] = flags;
    row[2] = color;
    row[3] = info.spread as u32;
    row[4] = info.draft as u32;
    row[5] = start;
    row[6] = count;
    row[7] = thermal_word(info);
    row
}

/// The reaction table [`react`] walks, grouped by actor as
/// [`props_table`] expects.
///
/// A world with no reactions in it would leave the buffer empty, which wgpu will
/// not bind, so a row is added in that case. No material's props point at it,
/// so it is never read.
pub fn rules_table(registry: &Registry) -> Vec<u32> {
    let rules = sorted_rules(registry);
    let mut words = Vec::new();
    for rule in &rules {
        words.extend_from_slice(&rule_row(rule));
    }
    if rules.is_empty() {
        // An actor id no material has, for good measure.
        let mut dead = [0u32; RULE_STRIDE];
        dead[0] = u32::MAX;
        words.extend_from_slice(&dead);
    }
    words
}

/// A rule's row: who, what sets it off, what it makes, how it looks, how
/// often, and the coldest and hottest the cell can be for it to fire, in
/// kelvin and both included. `above` and `below` are strict, so the range
/// starts one past the one and ends one short of the other.
fn rule_row(rule: &Rule) -> [u32; RULE_STRIDE] {
    let mut row = [0u32; RULE_STRIDE];
    row[0] = rule.actor as u32;
    row[1] = rule.trigger.map_or(NO_TRIGGER, u32::from);
    row[2] = rule.product as u32;
    row[3] = rule.look as u32;
    row[4] = rule.chance.max(1);
    row[5] = rule.above.map_or(0, |c| kelvin(c as f32) + 1);
    row[6] = rule
        .below
        .map_or(TEMP_MAX, |c| kelvin(c as f32).saturating_sub(1));
    row
}

/// The cheap integer hash the kernels use, for the host to use on the same
/// terms: [`crate::sim::Simulation::load`] gives a generated world its grain
/// with it, the way [`paint`] gives a brush stroke one. It is [`mix`] with
/// the multiplications spelled as wrapping, which is what they are on a GPU
/// and what a kernel cannot say.
pub fn hash(seed: u32) -> u32 {
    let mut v = seed;
    v ^= v >> 16;
    v = v.wrapping_mul(2_246_822_519);
    v ^= v >> 13;
    v = v.wrapping_mul(3_266_489_917);
    v ^= v >> 16;
    v
}

// ---------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------
//
// A kernel is launched over a rectangle of threads and each one finds its
// place from `ABSOLUTE_POS_X` and `ABSOLUTE_POS_Y`. Those are constants as far
// as the compiler checking this file can tell, so where one is multiplied
// into a hash it reports an overflow that never happens: on a GPU the
// multiplication wraps, which is the point of it. The kernels that hash their
// place say so with an `allow`.

/// A cheap integer hash. Two cells that differ anywhere, including in the
/// tick they are being asked about, come out uncorrelated. [`hash`] is the
/// same function for the host.
#[cube]
fn mix(seed: u32) -> u32 {
    let mut v = seed;
    v ^= v >> 16;
    v *= 2246822519u32;
    v ^= v >> 13;
    v *= 3266489917u32;
    v ^= v >> 16;
    v
}

/// What the neighbour `other` pushes into a cell at `temp` kelvin that
/// conducts `conduct`, in 256ths of a degree: the difference between them,
/// weighted by the lower conductivity of the pair.
#[cube]
fn inflow(other: u32, props: &[u32], conduct: u32, temp: i32) -> i32 {
    let theirs = (props[(other & 255) as usize * PROPS_STRIDE + 7] >> 20) & 255;
    u32::min(conduct, theirs) as i32 * (cell_kelvin(other) as i32 - temp)
}

/// Turn every cell that has something to react to into whatever it reacts into.
///
/// Reactions are written from one cell's point of view: a cell looks around,
/// finds a rule whose actor is its own material and whose trigger is next to it,
/// and becomes that rule's product. Nothing writes to a neighbour, so every cell
/// in the world can be decided at the same time from the same snapshot. A
/// two-sided reaction, like water and lava both turning to stone where they
/// meet, is two rules that happen to fire on the same tick.
///
/// The rules are grouped by actor and a material's row in `props` says where
/// its run of them starts and how long it is, so a cell only ever looks at
/// the rules for what it is. Most of the world is air, sand and stone, which
/// have none, and those cells are done after one read of their props row.
///
/// Before the rules, the heat. Every cell trades heat with its four
/// neighbours: each pair moves a share of the difference between them, the
/// share being the lower of their two conductivities out of 256, and a
/// quarter of that for each of the four. Both cells of a pair work that out
/// from the same snapshot, so the trade balances and heat is conserved. The
/// cell then pulls towards its material's resting temperature by its hold,
/// out of 256; a hold of 255 pins it there, and a hold of none leaves it to
/// drift back to the ambient temperature instead, far more slowly (see
/// [`LEAK_SHIFT`]). The arithmetic is in whole kelvin, with the rounding
/// dithered by the hash, since a difference of one degree would otherwise
/// never close.
/// A rule is then tested against the temperature the cell has just arrived
/// at, and a rule with no trigger needs no neighbour at all. What a rule
/// makes keeps the cell's temperature, unless the material made has one of
/// its own, which it starts at.
///
/// `width` and `height` are the world's, `frame` is the tick counter, and
/// `ambient` is the ambient temperature in kelvin, which is what a material
/// with no temperature of its own rests at.
#[cube(launch_unchecked)]
#[allow(arithmetic_overflow)]
pub fn react(
    src: &[u32],
    dst: &mut [u32],
    rules: &[u32],
    props: &[u32],
    width: u32,
    height: u32,
    frame: u32,
    ambient: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    if x >= width || y >= height {
        terminate!();
    }

    let place = y * width + x;
    let index = place as usize;
    let across = width as usize;
    let cell = src[index];
    let material = cell & 255;
    let row = material as usize * PROPS_STRIDE;

    // The heat. Word 7 of the props row is the resting temperature in the
    // low twelve bits, with the air's own standing for none, the hold in the
    // byte above, and the conductivity in the byte above that.
    let thermal = props[row + 7];
    let conduct = (thermal >> 20) & 255;
    let hold = ((thermal >> 12) & 255) as i32;
    let mut rest = (thermal & TEMP_MAX) as i32;
    if rest == AMBIENT_TEMP as i32 {
        rest = ambient as i32;
    }
    let temp = cell_kelvin(cell) as i32;

    // What the four neighbours push into this cell.
    let mut flux = 0i32;
    if x > 0 {
        flux += inflow(src[index - 1], props, conduct, temp);
    }
    if x + 1 < width {
        flux += inflow(src[index + 1], props, conduct, temp);
    }
    if y > 0 {
        flux += inflow(src[index - across], props, conduct, temp);
    }
    if y + 1 < height {
        flux += inflow(src[index + across], props, conduct, temp);
    }

    // A quarter of each neighbour's 256ths is a 1024th. The dither is a
    // fresh roll each tick, so the rounding is fair over time and a
    // difference of a degree still closes.
    let dice = mix(place * 2246822519u32 + frame * 668265263u32);
    let mut now = temp + ((flux + (dice & 1023) as i32) >> 10);
    if hold == 255 {
        now = rest;
    } else if hold == 0 {
        // Holding to nothing, it leaks towards the world's temperature.
        now = now + ((ambient as i32 - now + ((dice >> 10) & LEAK_MASK) as i32) >> LEAK_SHIFT);
    } else {
        now = now + ((hold * (rest - now) + ((dice >> 10) & 255) as i32) >> 8);
    }
    if now < 0 {
        now = 0;
    }
    if now > TEMP_MAX as i32 {
        now = TEMP_MAX as i32;
    }
    let heat = (now as u32) << TEMP_SHIFT;
    // Nothing happening is the common case, so say so up front, with the new
    // temperature over the material, grain and heading the cell had, and
    // only overwrite it if a rule fires.
    dst[index] = (cell & BELOW_TEMP) | heat;

    let start = props[row + 5];
    let end = start + props[row + 6];
    let mut rule = start;
    // The first rule to fire is the only one that does.
    let mut fired = false;
    while rule < end && !fired {
        let entry = rule as usize * RULE_STRIDE;
        // Roll the dice, then check the temperature, before looking around.
        // A rule that has lost its roll or is out of its range cannot fire
        // whatever the neighbours say, so this skips the reads.
        let chance = rules[entry + 4];
        let roll = mix(place * 2654435761u32 + frame * 374761393u32 + rule);
        let mut live = false;
        if roll % chance == 0 {
            live = now >= rules[entry + 5] as i32 && now <= rules[entry + 6] as i32;
        }
        if live {
            let trigger = rules[entry + 1];
            let look = rules[entry + 3];
            let mut found = false;

            if trigger == NO_TRIGGER {
                // A rule with no trigger fires on the temperature alone.
                found = true;
            } else {
                for oy in 0..3u32 {
                    for ox in 0..3u32 {
                        // Does this offset count, for the way this rule
                        // looks? Around is all eight. Ortho shares a row or
                        // a column with us. Above and below are one each.
                        let mut counts = look == 1;
                        if look == 0 && (ox == 1 || oy == 1) {
                            counts = true;
                        }
                        if look == 2 && ox == 1 && oy == 0 {
                            counts = true;
                        }
                        if look == 3 && ox == 1 && oy == 2 {
                            counts = true;
                        }
                        // A cell is not its own neighbour.
                        if ox == 1 && oy == 1 {
                            counts = false;
                        }

                        if counts {
                            let nx = x as i32 + ox as i32 - 1;
                            let ny = y as i32 + oy as i32 - 1;
                            if nx >= 0 && ny >= 0 && nx < width as i32 && ny < height as i32 {
                                let neighbour = src[(ny as u32 * width + nx as u32) as usize];
                                if (neighbour & 255) == trigger {
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }

            if found {
                // The grain is rolled afresh; the heading is the cell's own
                // and carries over. So is the temperature, unless the
                // product has one of its own, which it starts at: steam
                // comes off at the boil whatever made it, and a flame is
                // lit at a flame's heat.
                let product = rules[entry + 2];
                let born = props[product as usize * PROPS_STRIDE + 7] & TEMP_MAX;
                let mut warmth = heat;
                if born != AMBIENT_TEMP {
                    warmth = born << TEMP_SHIFT;
                }
                let variant = mix(place + frame * 747796405u32) & 255;
                dst[index] = product | (variant << 8) | (cell & HEADING) | warmth;
                fired = true;
            }
        }
        rule += 1;
    }
}

/// Whether a heavier cell sitting above a lighter one should trade places.
///
/// This one test is the whole of gravity here. Either the heavy one sinks,
/// which needs it to move under its own weight and needs the light one to
/// give way, or the light one floats up past it, which needs the same two
/// things of the other cell. Sand falling through air, sand sinking through
/// water and water floating on lava are all this, with different numbers.
#[cube]
fn trades(top_density: u32, top_flags: u32, low_density: u32, low_flags: u32) -> bool {
    let sinks = (top_flags & FLAG_MOBILE) != 0 && (low_flags & FLAG_PASSABLE) != 0;
    let floats = (low_flags & FLAG_MOBILE) != 0 && (top_flags & FLAG_PASSABLE) != 0;
    top_density > low_density && (sinks || floats)
}

/// Whether a cell should sink into the one under it this pass: [`trades`],
/// with one exception. A gas only a little heavier than the air, sinking
/// into it, only does so on some passes, with odds that grow with how much
/// heavier it is, from none for the air itself to every pass for a cell
/// sixteen heavier. So a heavy gas settles slowly, the way a fog does,
/// rather than pouring down like water, and while it is settling the
/// lightest breeze carries it, since it still has room to fall. `thin` is
/// the air's density, and the air is the one passable thing that does not
/// move under its own weight, which is how it is told apart.
#[cube]
fn sinks(
    top_density: u32,
    top_flags: u32,
    low_density: u32,
    low_flags: u32,
    thin: u32,
    roll: u32,
) -> bool {
    // Anything but a light gas over air goes every pass.
    let always = (low_flags & FLAG_MOBILE) != 0 || low_density != thin || top_density >= thin + 16;
    // The gas is heavier than the air whenever this is asked for real, and
    // where it is not, the answer is thrown away with the rest.
    let lucky = roll < (top_density - thin) * 16;
    trades(top_density, top_flags, low_density, low_flags) && (always || lucky)
}

/// Whether a liquid cell wants to creep one place in the direction
/// `heading` this pass: `1` for right, `0` for left.
///
/// A liquid only creeps once it has landed, and only as often as its
/// runniness says. Which way is the cell's own to keep: bit sixteen of
/// the cell word is the way it is heading, and it keeps going that way
/// until something stops it, when it turns round (see where this is
/// called). That is what makes water level off in a straight run rather
/// than a random walk, which took as long again for every doubling of the
/// distance and left a poured pool humped for many seconds. A gas has no
/// level to find, so it takes a fresh coin for its heading each pass
/// instead and drifts, which is what keeps a flame licking about rather
/// than leaning steadily one way. A gas is anything lighter than the air,
/// or heavier by less than [`sinks`] lets fall at full speed, so a heavy
/// gas that has settled drifts about along the ground rather than running
/// flat like water. `thin` is the air's density, which is what tells them
/// apart. `free` is whether the cell could fall instead.
#[cube]
fn wants(
    cell: u32,
    density: u32,
    flags: u32,
    spread: u32,
    free: bool,
    heading: u32,
    thin: u32,
    coin: u32,
    roll: u32,
) -> bool {
    let mut way = (cell >> 16) & 1;
    if density < thin + 16 {
        way = coin;
    }
    (flags & FLAG_LIQUID) != 0 && !free && roll < spread && way == heading
}

/// Whether a cell resting on something is loose enough to roll off it
/// this pass. A grain always is, and so is a runny liquid, but a thick one
/// like lava mostly holds its shape and only slumps now and then, which is
/// what lets it heap up into a mound and ooze down a slope rather than
/// sheeting off it the way water does. The odds come from the same
/// runniness that sets how fast it creeps sideways, four times over, since
/// the weight of a heap pushes harder than a pool finding its level does;
/// any less and poured lava stands up in a spike rather than a dome.
#[cube]
fn slumps(flags: u32, spread: u32, roll: u32) -> bool {
    (flags & FLAG_LIQUID) == 0 || roll <= spread * 4
}

/// How much wind a cell feels beyond what it takes to move it, in cells per
/// tick. Zero or less means the wind is not enough.
///
/// Loose material already in the air goes with the lightest breeze, which is
/// what leans a falling stream. The same material once it has landed needs
/// a real gust, which is what keeps a dune from blowing apart in the day's
/// weather. Anything else that moves at all, water say, needs a stiff one,
/// and only ever gets its surface ruffled. `free` is whether the cell
/// could fall straight down, which is what tells the airborne from the
/// settled.
#[cube]
fn urge(flags: u32, free: bool, wind: f32) -> f32 {
    let mut threshold = 2.0f32;
    if (flags & FLAG_WINDBORNE) != 0 {
        threshold = 0.5f32;
        if free {
            threshold = 0.0f32;
        }
    }
    wind - threshold
}

/// Whether an updraft holds a cell up this pass instead of letting it fall.
///
/// The odds climb with the wind, and reach certainty one cell per tick past
/// what it takes to move the cell at all, so a gust that is strong enough
/// does not merely slow sand down but lifts it clean off the ground. Only
/// loose, windborne material is ever lifted: water and lava are too heavy
/// for any wind here, and a plume of steam off a boiling contact, which
/// blows as hard as the wind can, would otherwise carry the lava that
/// made it up into the sky.
#[cube]
fn held(flags: u32, free: bool, lift: f32, roll: u32) -> bool {
    let excess = urge(flags, free, lift);
    (flags & FLAG_MOBILE) != 0
        && (flags & FLAG_WINDBORNE) != 0
        && excess > 0.0
        && (roll as f32) < excess * 256.0
}

/// Whether a cell should slide one place into its neighbour, sideways or
/// against gravity.
///
/// Two quite different things end up here, because they need the same room
/// to happen: a liquid levelling itself out, and a gust shoving something
/// downwind. `creep` is whether the liquid wants to go this way this pass,
/// which [`wants`] decides, and is passed as false for a vertical pair,
/// where only the wind clause can fire. `free` is whether the cell
/// could have fallen straight down instead, since loose material only
/// rides a breeze while it is still in the air. `downwind` is the wind
/// blowing from this cell towards its neighbour, in cells per tick.
#[cube]
fn slides(
    from_density: u32,
    from_flags: u32,
    creep: bool,
    free: bool,
    into_density: u32,
    into_flags: u32,
    downwind: f32,
    roll: u32,
) -> bool {
    // Room to move: it has to move under its own weight at all, and where it
    // is going has to give way and be lighter than it. Air is the
    // exception to lighter: it moves under nothing's weight and so holds
    // no place of its own, which is what lets a gas that is lighter than
    // the air still drift through it and be blown about in it.
    let blocked = from_density <= into_density && (into_flags & FLAG_MOBILE) != 0;
    let room = (from_flags & FLAG_MOBILE) != 0 && (into_flags & FLAG_PASSABLE) != 0 && !blocked;

    // The wind. A pass moves a cell one place at most and there are three
    // passes a tick, so odds of a third per cell per tick of wind is what
    // makes a grain in the air travel at the speed of the air around it.
    let excess = urge(from_flags, free, downwind);
    let blown = excess > 0.0 && (roll as f32) < excess * 85.0;

    // That, or a liquid with nowhere left to fall creeping sideways to find
    // its level.
    room && (creep || blown)
}

/// Move everything that has somewhere to go, one two-by-two block at a time.
///
/// Each invocation owns one block: it reads the four cells, shuffles them among
/// themselves, and writes all four back. Because no two blocks share a cell,
/// the whole grid moves at once without any of it needing to agree on an order.
/// `pass` says which pass of the tick this is; its lowest bit shifts the
/// block grid by one cell so the seams land somewhere different each pass.
///
/// Four things can move a cell, and they are tried in this order: it falls, it
/// tumbles off a pile, a liquid creeps sideways to find its level, and the wind
/// shoves it. Which of them applies to a given material is decided entirely by
/// the props table. A strong enough updraft also stops a cell from falling in
/// the first place, which is what lets a gust pick sand up off the ground and
/// carry it rather than only nudge it along.
///
/// The source buffer is only read, so the block is free to peek at cells outside
/// itself. It does that to ask whether a cell has anywhere to fall, which is
/// what stops a liquid from spreading sideways while it is still in mid air.
///
/// `wind` is the velocity field the fluid kernels leave behind, one vector per
/// two-by-two block of cells in cells per tick, and `breeze` is the prevailing
/// wind added to every cell's sideways component on top of it. `width` and
/// `height` are the world's and `frame` is the tick counter.
#[cube(launch_unchecked)]
#[allow(arithmetic_overflow)]
pub fn movement(
    src: &[u32],
    dst: &mut [u32],
    props: &[u32],
    wind: &[f32],
    width: u32,
    height: u32,
    frame: u32,
    pass: u32,
    breeze: f32,
) {
    // The block this invocation owns. Odd passes shift it by one cell so the
    // lines it cuts the grid along are not the same twice running.
    let phase = (pass & 1) as i32;
    let x0 = (ABSOLUTE_POS_X * 2) as i32 - phase;
    let y0 = (ABSOLUTE_POS_Y * 2) as i32 - phase;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    // Which of the block's rows and columns are inside the world. The shift puts
    // one row and one column outside it at each edge on every other pass.
    let left_in = x0 >= 0 && x0 < width as i32;
    let right_in = x1 >= 0 && x1 < width as i32;
    let top_in = y0 >= 0 && y0 < height as i32;
    let low_in = y1 >= 0 && y1 < height as i32;
    if !(left_in || right_in) || !(top_in || low_in) {
        terminate!();
    }

    // Indices for the four corners. Clamped, so the arithmetic is always in
    // bounds even for a corner that is outside the world; the flags above are
    // what decide whether a corner is really there.
    let lx = clamp(x0, 0, width as i32 - 1) as u32;
    let rx = clamp(x1, 0, width as i32 - 1) as u32;
    let ty = clamp(y0, 0, height as i32 - 1) as u32;
    let by = clamp(y1, 0, height as i32 - 1) as u32;
    let index_a = (ty * width + lx) as usize;
    let index_b = (ty * width + rx) as usize;
    let index_c = (by * width + lx) as usize;
    let index_d = (by * width + rx) as usize;

    // The four cells, laid out as
    //
    //     a b
    //     c d
    //
    // alongside the row each one's material has in the props table. A corner
    // outside the world reads as the wall row at the end of the table, so it
    // neither moves nor lets anything through.
    let wall = props.len() - PROPS_STRIDE;
    let mut a = 0u32;
    let mut pa = wall;
    if left_in && top_in {
        a = src[index_a];
        pa = (a & 255) as usize * PROPS_STRIDE;
    }
    let mut b = 0u32;
    let mut pb = wall;
    if right_in && top_in {
        b = src[index_b];
        pb = (b & 255) as usize * PROPS_STRIDE;
    }
    let mut c = 0u32;
    let mut pc = wall;
    if left_in && low_in {
        c = src[index_c];
        pc = (c & 255) as usize * PROPS_STRIDE;
    }
    let mut d = 0u32;
    let mut pd = wall;
    if right_in && low_in {
        d = src[index_d];
        pd = (d & 255) as usize * PROPS_STRIDE;
    }

    // Can each corner fall straight down? One bit each. This looks at the source
    // buffer, which nothing is writing to, so a block is free to read past its
    // own edge here, which matters because the cell under the bottom row belongs
    // to the next block along.
    //
    // It is the one thing the rest of the pass needs to know about a cell beyond
    // its own material. A liquid with room left below it has no business
    // spreading sideways instead of falling, a grain that has settled has no
    // business riding the breeze, and this is what tells those apart from the
    // ones in mid air.
    let mut freedom = 0u32;
    for corner in 0..4u32 {
        let cx = x0 + (corner & 1) as i32;
        let cy = y0 + ((corner >> 1) & 1) as i32;
        if cx >= 0 && cy >= 0 && cx < width as i32 && cy + 1 < height as i32 {
            let here = src[(cy as u32 * width + cx as u32) as usize];
            let ph = (here & 255) as usize * PROPS_STRIDE;
            let under = src[((cy + 1) as u32 * width + cx as u32) as usize];
            let pu = (under & 255) as usize * PROPS_STRIDE;
            if trades(props[ph], props[ph + 1], props[pu], props[pu + 1]) {
                freedom |= 1u32 << corner;
            }
        }
    }
    // These travel with the cell from here on, not with the corner it started
    // in. A drop of water that falls from the top of the block to the bottom of
    // it still has open air under the block, and carrying its answer down with
    // it is what stops it from also creeping sideways on the same pass, halfway
    // through the air. Every swap below therefore moves three things: the cell,
    // the row its material has in the props table, and this.
    let mut free_a = (freedom & 1) != 0;
    let mut free_b = (freedom & 2) != 0;
    let mut free_c = (freedom & 4) != 0;
    let mut free_d = (freedom & 8) != 0;

    // One roll per decision the block makes, all cut from a single hash.
    let dice = mix((ABSOLUTE_POS_Y * 65536 + ABSOLUTE_POS_X) * 2654435761u32
        + frame * 374761393u32
        + pass * 668265263u32);
    let roll_ab = dice & 255;
    let roll_cd = (dice >> 8) & 255;
    let roll_ac = (dice >> 16) & 255;
    let roll_bd = (dice >> 24) & 255;
    let flip = (dice >> 7) & 1;

    // A second handful: the odds of a thick liquid slumping this pass, and a
    // coin per row for which way a gas drifts.
    let coins = mix(dice);
    let roll_slump = coins & 255;
    let coin_top = (coins >> 8) & 1;
    let coin_low = (coins >> 9) & 1;
    // And the odds of a heavy gas settling this pass, one per column.
    let roll_sink_left = (coins >> 16) & 255;
    let roll_sink_right = (coins >> 24) & 255;
    let thin = props[0];

    // The wind at the block: the day's prevailing breeze plus whatever the
    // fluid is doing here. The fluid is stilled inside anything solid and
    // slowed inside sand and water, so the block takes the strongest of its
    // four corners: a grain on the surface of a heap then feels the air
    // blowing over it rather than the calm inside the pile it sits on. Up is
    // negative, since rows count downwards, so the lift is the vertical
    // component the other way up.
    //
    // The wind grid is half the world's size each way, so a corner's wind is
    // the wind cell over the two-by-two block it sits in. An unshifted block
    // sits in exactly one; a shifted one straddles up to four.
    let wind_w = (width + 1) / 2;
    let at_a = ((ty / 2) * wind_w + lx / 2) as usize * 2;
    let mut air_x = wind[at_a];
    let mut air_y = wind[at_a + 1];
    let mut strongest = air_x * air_x + air_y * air_y;
    let at_b = ((ty / 2) * wind_w + rx / 2) as usize * 2;
    let b_x = wind[at_b];
    let b_y = wind[at_b + 1];
    let speed_b = b_x * b_x + b_y * b_y;
    if speed_b > strongest {
        air_x = b_x;
        air_y = b_y;
        strongest = speed_b;
    }
    let at_c = ((by / 2) * wind_w + lx / 2) as usize * 2;
    let c_x = wind[at_c];
    let c_y = wind[at_c + 1];
    let speed_c = c_x * c_x + c_y * c_y;
    if speed_c > strongest {
        air_x = c_x;
        air_y = c_y;
        strongest = speed_c;
    }
    let at_d = ((by / 2) * wind_w + rx / 2) as usize * 2;
    let d_x = wind[at_d];
    let d_y = wind[at_d + 1];
    let speed_d = d_x * d_x + d_y * d_y;
    if speed_d > strongest {
        air_x = d_x;
        air_y = d_y;
    }
    let wind_x = breeze + air_x;
    let wind_y = air_y;
    let lift = -wind_y;

    // A gust does not only push: blowing along a surface it kicks loose grains
    // up off it, and whatever it has picked up it keeps aloft for as long as it
    // blows hard, the way a dust storm carries sand rather than rolling it. So
    // most of the sideways wind counts as lift for holding a cell up, and for
    // getting one off the ground, though not for carrying one that is already
    // in the air any higher.
    let hold = lift + wind_x.abs() * 0.8;

    // An updraft strong enough holds a cell up. That is decided before gravity
    // gets a look in, and it stops the tumble too, since a grain that is being
    // carried is not resting on anything to roll off. Only the top cell of a
    // column can be held: it is the one that would fall.
    let held_left = held(props[pa + 1], free_a, hold, roll_ac);
    let held_right = held(props[pb + 1], free_b, hold, roll_bd);

    // Gravity, one column at a time. Whether a column moved is remembered,
    // because a grain that has just fallen has had its move for this pass and
    // must not then also roll off to the side.
    let mut fell_left = false;
    if !held_left
        && sinks(
            props[pa],
            props[pa + 1],
            props[pc],
            props[pc + 1],
            thin,
            roll_sink_left,
        )
    {
        let cell = a;
        a = c;
        c = cell;
        let row = pa;
        pa = pc;
        pc = row;
        let fall = free_a;
        free_a = free_c;
        free_c = fall;
        fell_left = true;
    }
    let mut fell_right = false;
    if !held_right
        && sinks(
            props[pb],
            props[pb + 1],
            props[pd],
            props[pd + 1],
            thin,
            roll_sink_right,
        )
    {
        let cell = b;
        b = d;
        d = cell;
        let row = pb;
        pb = pd;
        pd = row;
        let fall = free_b;
        free_b = free_d;
        free_d = fall;
        fell_right = true;
    }

    // Tumbling: a grain that could not go straight down rolls off to one side
    // instead, which is what stops a pile from stacking into a tower and gives
    // it its slope. Which diagonal is tried first is down to the dice, or every
    // pile would lean the same way. A thick liquid only gets to on some passes.
    for turn in 0..2u32 {
        if ((turn + flip) & 1) == 0 {
            // a rolls down to the right.
            if !held_left
                && !fell_left
                && slumps(props[pa + 1], props[pa + 3], roll_slump)
                && sinks(
                    props[pa],
                    props[pa + 1],
                    props[pd],
                    props[pd + 1],
                    thin,
                    roll_sink_left,
                )
            {
                let cell = a;
                a = d;
                d = cell;
                let row = pa;
                pa = pd;
                pd = row;
                let fall = free_a;
                free_a = free_d;
                free_d = fall;
            }
        } else {
            // b rolls down to the left.
            if !held_right
                && !fell_right
                && slumps(props[pb + 1], props[pb + 3], roll_slump)
                && sinks(
                    props[pb],
                    props[pb + 1],
                    props[pc],
                    props[pc + 1],
                    thin,
                    roll_sink_right,
                )
            {
                let cell = b;
                b = c;
                c = cell;
                let row = pb;
                pb = pc;
                pc = row;
                let fall = free_b;
                free_b = free_c;
                free_c = fall;
            }
        }
    }

    // Sideways: a liquid finding its level, and the wind.
    //
    // Top row. The left cell can only go right within the block and the right
    // cell only left, so each is asked about that way alone; a cell heading
    // the other way gets its turn next pass, when the shifted cut puts it on
    // the other side of a pair. Only one of the two can ever move, since the
    // test needs the cell that moves to be the heavier, but they are written
    // as one choice so that a trade cannot be undone by the next line. A
    // liquid that wanted to go and could not has run into something, a wall
    // or its own kind, and turns round: that is the whole of how a run of
    // water finds the edge of a pool and comes back.
    let want_a = wants(
        a,
        props[pa],
        props[pa + 1],
        props[pa + 3],
        free_a,
        1,
        thin,
        coin_top,
        roll_ab,
    );
    let want_b = wants(
        b,
        props[pb],
        props[pb + 1],
        props[pb + 3],
        free_b,
        0,
        thin,
        coin_top,
        roll_ab,
    );
    if slides(
        props[pa],
        props[pa + 1],
        want_a,
        free_a,
        props[pb],
        props[pb + 1],
        wind_x,
        roll_ab,
    ) {
        let cell = a;
        a = b;
        b = cell;
        let row = pa;
        pa = pb;
        pb = row;
        let fall = free_a;
        free_a = free_b;
        free_b = fall;
    } else if slides(
        props[pb],
        props[pb + 1],
        want_b,
        free_b,
        props[pa],
        props[pa + 1],
        -wind_x,
        roll_ab,
    ) {
        let cell = b;
        b = a;
        a = cell;
        let row = pb;
        pb = pa;
        pa = row;
        let fall = free_b;
        free_b = free_a;
        free_a = fall;
    } else {
        if want_a {
            a ^= HEADING;
        }
        if want_b {
            b ^= HEADING;
        }
    }

    // Bottom row.
    let want_c = wants(
        c,
        props[pc],
        props[pc + 1],
        props[pc + 3],
        free_c,
        1,
        thin,
        coin_low,
        roll_cd,
    );
    let want_d = wants(
        d,
        props[pd],
        props[pd + 1],
        props[pd + 3],
        free_d,
        0,
        thin,
        coin_low,
        roll_cd,
    );
    if slides(
        props[pc],
        props[pc + 1],
        want_c,
        free_c,
        props[pd],
        props[pd + 1],
        wind_x,
        roll_cd,
    ) {
        let cell = c;
        c = d;
        d = cell;
        let row = pc;
        pc = pd;
        pd = row;
        let fall = free_c;
        free_c = free_d;
        free_d = fall;
    } else if slides(
        props[pd],
        props[pd + 1],
        want_d,
        free_d,
        props[pc],
        props[pc + 1],
        -wind_x,
        roll_cd,
    ) {
        let cell = d;
        d = c;
        c = cell;
        let row = pd;
        pd = pc;
        pc = row;
        let fall = free_d;
        free_d = free_c;
        free_c = fall;
    } else {
        if want_c {
            c ^= HEADING;
        }
        if want_d {
            d ^= HEADING;
        }
    }

    // Up and down the columns, for a gust swept that way. Liquids do not creep
    // vertically, so that is passed as false and only the wind can fire.
    // The same roll decided whether the column was held up, so a grain the
    // updraft is holding is the one it then lifts, and it rises steadily rather
    // than bobbing. A cell on the ground is kicked up by the sideways wind as
    // well; one already flying only rises in a true updraft. As with being
    // held, only windborne material is ever carried up.
    let mut rise_c = lift;
    if !free_c {
        rise_c = hold;
    }
    if (props[pc + 1] & FLAG_WINDBORNE) == 0 {
        rise_c = 0.0f32;
    }
    let mut rise_d = lift;
    if !free_d {
        rise_d = hold;
    }
    if (props[pd + 1] & FLAG_WINDBORNE) == 0 {
        rise_d = 0.0f32;
    }
    if slides(
        props[pa],
        props[pa + 1],
        false,
        free_a,
        props[pc],
        props[pc + 1],
        wind_y,
        roll_ac,
    ) {
        // This is the last trade of the pass, so only the cells themselves
        // change places; nothing reads their rows or their footing again.
        let cell = a;
        a = c;
        c = cell;
    } else if slides(
        props[pc],
        props[pc + 1],
        false,
        free_c,
        props[pa],
        props[pa + 1],
        rise_c,
        roll_ac,
    ) {
        let cell = c;
        c = a;
        a = cell;
    }
    if slides(
        props[pb],
        props[pb + 1],
        false,
        free_b,
        props[pd],
        props[pd + 1],
        wind_y,
        roll_bd,
    ) {
        let cell = b;
        b = d;
        d = cell;
    } else if slides(
        props[pd],
        props[pd + 1],
        false,
        free_d,
        props[pb],
        props[pb + 1],
        rise_d,
        roll_bd,
    ) {
        let cell = d;
        d = b;
        b = cell;
    }

    // Put the block back. Every cell of the world belongs to exactly one block
    // on any given pass, so between them these writes fill the whole buffer.
    if left_in && top_in {
        dst[index_a] = a;
    }
    if right_in && top_in {
        dst[index_b] = b;
    }
    if left_in && low_in {
        dst[index_c] = c;
    }
    if right_in && low_in {
        dst[index_d] = d;
    }
}

/// Stamp a filled circle of one material into the grid: the brush.
///
/// Painting material zero, which is air, is how the eraser works.
///
/// `width` and `height` are the world's. `seed` changes every stroke, so two
/// strokes in the same place do not come out with the same grain, and
/// `kelvin` is the temperature to paint at: the material's own if it has
/// one, otherwise the air's. The circle is `radius` cells about `cx`, `cy`.
#[cube(launch_unchecked)]
pub fn paint(
    cells: &mut [u32],
    width: u32,
    height: u32,
    seed: u32,
    kelvin: u32,
    cx: i32,
    cy: i32,
    radius: i32,
    material: u32,
) {
    // The launch covers the brush's bounding square, so a thread's place is
    // an offset from the centre rather than a place in the world.
    let dx = ABSOLUTE_POS_X as i32 - radius;
    let dy = ABSOLUTE_POS_Y as i32 - radius;
    let x = cx + dx;
    let y = cy + dy;
    let inside = x >= 0 && y >= 0 && x < width as i32 && y < height as i32;
    if inside && dx * dx + dy * dy <= radius * radius {
        let place = y as u32 * width + x as u32;
        // Frozen at the moment it is painted, so a grain keeps its shade as it
        // moves rather than shimmering.
        // A grain in the second byte, and a heading for a liquid in the bit
        // above it, so a painted pool sets off both ways rather than all one,
        // and the temperature above that.
        let grain = mix(seed + place * 2654435761u32) & 511;
        cells[place as usize] = material | (grain << 8) | (kelvin << TEMP_SHIFT);
    }
}

/// Fill a rectangle of the grid with one material: a floor, or a pool.
///
/// The rectangle runs from `x0`, `y0` to `x1`, `y1`, both corners included,
/// and the host has already clipped it to the grid, which is `width` cells
/// across. `seed` and `kelvin` are as for [`paint`], and each cell gets its
/// grain the same way.
#[cube(launch_unchecked)]
pub fn fill(
    cells: &mut [u32],
    width: u32,
    seed: u32,
    kelvin: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    material: u32,
) {
    // The launch covers the rectangle from its top left corner, rounded up
    // to whole groups, so a thread's place is an offset from that corner.
    let x = x0 + ABSOLUTE_POS_X;
    let y = y0 + ABSOLUTE_POS_Y;
    if x <= x1 && y <= y1 {
        let place = y * width + x;
        let grain = mix(seed + place * 2654435761u32) & 511;
        cells[place as usize] = material | (grain << 8) | (kelvin << TEMP_SHIFT);
    }
}

/// How many words a set of materials takes: a bit for every id a cell could
/// hold. See [`listed`].
pub const SET_WORDS: usize = MAX_MATERIALS / 32;

/// Whether `material` is in `set`, which is [`SET_WORDS`] words with one bit
/// per material id, the lowest bit of the first word being id zero.
#[cube]
fn listed(set: &[u32], material: u32) -> bool {
    ((set[(material >> 5) as usize] >> (material & 31)) & 1) != 0
}

/// [`fill`], but only over the materials in `over`: a cell holding anything
/// else is left as it is. That is how a wave floods the open air and tears
/// out the trees in its way while the ground under it stands.
///
/// The rectangle can also be cut along a slanting line, which is how the
/// same wave gets a sloping face instead of a flight of steps. The line
/// crosses the rectangle's left edge at row `cut0` and its right edge at row
/// `cut1`, and `side` says which part is filled: 1 for the cells on the line
/// and below it, -1 for those on it and above, and 0 for all of them, with
/// no cut at all. The two rows need not be inside the rectangle, but the
/// host keeps them within a few world heights of it so the sums here stay
/// well inside an `i32`.
///
/// `over` is a set of materials as [`listed`] reads one. Everything else is
/// as for [`fill`].
#[cube(launch_unchecked)]
pub fn fill_over(
    cells: &mut [u32],
    over: &[u32],
    width: u32,
    seed: u32,
    kelvin: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    material: u32,
    cut0: i32,
    cut1: i32,
    side: i32,
) {
    let x = x0 + ABSOLUTE_POS_X;
    let y = y0 + ABSOLUTE_POS_Y;
    // How far below the line this cell is, times the rectangle's width, so
    // that it is all whole numbers. Above the line it is negative. A
    // rectangle one cell wide has a line that is just the row `cut0`.
    let span = i32::max((x1 - x0) as i32, 1);
    let under = (y as i32 - cut0) * span - (cut1 - cut0) * ABSOLUTE_POS_X as i32;
    if x <= x1 && y <= y1 && under * side >= 0 {
        let place = y * width + x;
        let index = place as usize;
        if listed(over, cells[index] & 255) {
            let grain = mix(seed + place * 2654435761u32) & 511;
            cells[index] = material | (grain << 8) | (kelvin << TEMP_SHIFT);
        }
    }
}

/// Find where the ground starts in every column: the lie of the land.
///
/// Each thread takes one column and climbs it from the floor for as long as
/// there is something there: rock and soil, and a dune of sand or a sea
/// lying on them too. Only air and the gases are nothing, told apart by
/// their density as they are for [`gives_way`]. `tops` gets the row of the
/// highest cell of that stack, or `height` for a column with nothing on the
/// floor. A material in `through` does not count either, so a survey can
/// look past the trees standing on a hill to the hill, or past the sea to
/// its bed.
///
/// The count stops at the first cell that is not ground, so a cave makes
/// the ground as low as the cave's floor, and a grain falling through the
/// air above is not taken for a hilltop. `width` and `height` are the
/// world's, and the launch is one row of threads, a column each.
#[cube(launch_unchecked)]
pub fn ground(
    cells: &[u32],
    props: &[u32],
    through: &[u32],
    tops: &mut [u32],
    width: u32,
    height: u32,
) {
    let x = ABSOLUTE_POS_X;
    if x >= width || ABSOLUTE_POS_Y != 0 {
        terminate!();
    }
    let mut top = height;
    let mut solid = true;
    while top > 0 && solid {
        let material = cells[((top - 1) * width + x) as usize] & 255;
        let density = props[material as usize * PROPS_STRIDE];
        solid = density >= props[0] + 16 && !listed(through, material);
        if solid {
            top -= 1;
        }
    }
    tops[x as usize] = top;
}

/// Whether a projectile made of `own` can fly through a cell of `material`:
/// only if that is air, a gas, or more of the projectile itself. Anything
/// with weight to it, a grain of sand in mid air included, is something to
/// hit. The air's density is the first word of the table, and a gas is
/// whatever is lighter than that or less than sixteen heavier, as it is for
/// [`sinks`].
#[cube]
fn gives_way(props: &[u32], material: u32, own: u32) -> bool {
    material == own || props[material as usize * PROPS_STRIDE] < props[0] + 16
}

/// Fly a projectile for one tick: the first half of a shot. [`burst`] is the
/// second.
///
/// A projectile is a blob of one material, `radius` cells about its centre,
/// and it is the blob that says the projectile is still flying: if the cell
/// at `x0`, `y0` does not hold that material there is nothing to move, and
/// nothing happens. So the host never has to be told that a shot has landed.
/// It goes on asking for the next leg of the flight, and once the blob is
/// gone the asking does nothing.
///
/// Otherwise the centre is walked along the line to `x1`, `y1` a cell at a
/// time, and the first cell in the way that does not give way stops it, as
/// does the edge of the world (see [`gives_way`]). Where
/// it gets to without being stopped, the blob is put down again; where it is
/// stopped, the place is written to `impact` for [`burst`] to go off at.
/// Either way the old blob comes up, and about half of it, and of the line
/// flown, is left as `trail`.
///
/// `head`, `trail` and `air` are cell words without a grain: a material in
/// the low byte and its temperature above. `impact` is three words: where
/// it hit, and whether it did. This is launched as a single thread, since it
/// reads what it has itself just written. `width` and `height` are the
/// world's.
#[cube(launch_unchecked)]
pub fn fly(
    cells: &mut [u32],
    props: &[u32],
    impact: &mut [u32],
    width: u32,
    height: u32,
    seed: u32,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    radius: i32,
    head: u32,
    trail: u32,
    air: u32,
) {
    if ABSOLUTE_POS_X != 0 || ABSOLUTE_POS_Y != 0 {
        terminate!();
    }
    impact[2] = 0u32;
    let own = head & 255;

    let mut flying = false;
    if x0 >= 0 && y0 >= 0 && x0 < width as i32 && y0 < height as i32 {
        flying = (cells[(y0 as u32 * width + x0 as u32) as usize] & 255) == own;
    }
    if flying {
        // The old blob comes up first, so that what is put down afterwards,
        // the trail along the line and the blob at the end of it, is not
        // rubbed out again where the two overlap.
        for oy in 0..(radius * 2 + 1) {
            for ox in 0..(radius * 2 + 1) {
                let dx = ox - radius;
                let dy = oy - radius;
                let x = x0 + dx;
                let y = y0 + dy;
                let inside = x >= 0 && y >= 0 && x < width as i32 && y < height as i32;
                if inside && dx * dx + dy * dy <= radius * radius {
                    let place = y as u32 * width + x as u32;
                    if (cells[place as usize] & 255) == own {
                        let roll = mix(seed + place * 2654435761u32);
                        let mut left = air;
                        if (roll & 1024) != 0 {
                            left = trail | ((roll & 511) << 8);
                        }
                        cells[place as usize] = left;
                    }
                }
            }
        }

        // The walk. The line is stepped along its longer side, so each step
        // moves at most one cell each way, and a step that moves both ways
        // has to find the corner it cuts clear as well, or a projectile
        // would slip through a wall one cell thick that runs across its
        // path.
        let across = x1 - x0;
        let down = y1 - y0;
        let steps = i32::max(across.abs(), down.abs());
        let mut cx = x0;
        let mut cy = y0;
        let mut hit = false;
        let mut step = 1;
        while step <= steps && !hit {
            let part = step as f32 / steps as f32;
            let nx = (x0 as f32 + across as f32 * part + 0.5).floor() as i32;
            let ny = (y0 as f32 + down as f32 * part + 0.5).floor() as i32;
            let mut open = false;
            if nx >= 0 && ny >= 0 && nx < width as i32 && ny < height as i32 {
                let ahead = cells[(ny as u32 * width + nx as u32) as usize] & 255;
                open = gives_way(props, ahead, own);
                if nx != cx && ny != cy {
                    let corner = cells[(cy as u32 * width + nx as u32) as usize] & 255;
                    open = open && gives_way(props, corner, own);
                }
            }
            if open {
                // An ember where it has just been, now and then.
                let place = cy as u32 * width + cx as u32;
                let roll = mix(seed + place * 2246822519u32 + step as u32);
                if (roll & 1024) != 0 && (cells[place as usize] & 255) == (air & 255) {
                    cells[place as usize] = trail | ((roll & 511) << 8);
                }
                cx = nx;
                cy = ny;
            } else {
                hit = true;
            }
            step += 1;
        }

        if hit {
            impact[0] = cx as u32;
            impact[1] = cy as u32;
            impact[2] = 1u32;
        } else {
            // Still flying: the blob goes down where it got to, into
            // whatever air there is for it. The centre is always written,
            // since that is the cell the next leg looks for.
            for oy in 0..(radius * 2 + 1) {
                for ox in 0..(radius * 2 + 1) {
                    let dx = ox - radius;
                    let dy = oy - radius;
                    let x = cx + dx;
                    let y = cy + dy;
                    let inside = x >= 0 && y >= 0 && x < width as i32 && y < height as i32;
                    if inside && dx * dx + dy * dy <= radius * radius {
                        let place = y as u32 * width + x as u32;
                        if gives_way(props, cells[place as usize] & 255, own) {
                            let grain = mix(seed + place * 2654435761u32) & 511;
                            cells[place as usize] = head | (grain << 8);
                        }
                    }
                }
            }
        }
    }
}

/// Go off where [`fly`] says a projectile hit, if it says one did: the
/// second half of a shot.
///
/// The blast is a circle of `radius` cells about the place in `impact`.
/// Inside `core_radius` everything becomes `core`, whatever it was, and
/// outside that the air and any gas in it becomes `shell`, so a meteor
/// leaves a molten crater in the ground and a ball of flame over it. A
/// `core_radius` below zero is no core at all. The air is thrown outwards
/// as well: `push` is the wind added at the centre, in cells per tick,
/// pointing away from it and fading to nothing at the rim, which is what
/// flings the flames apart and lifts the sand around the crater.
///
/// `core` and `shell` are cell words without a grain. `width` and `height`
/// are the world's, and the launch covers the blast's bounding square, the
/// way [`paint`]'s covers the brush's, but about a centre only the GPU
/// knows. When nothing hit this tick, which is nearly always, every thread
/// is done after one read.
#[cube(launch_unchecked)]
pub fn burst(
    cells: &mut [u32],
    wind: &mut [f32],
    props: &[u32],
    impact: &[u32],
    width: u32,
    height: u32,
    seed: u32,
    radius: i32,
    core_radius: i32,
    core: u32,
    shell: u32,
    push: f32,
) {
    if impact[2] == 0 {
        terminate!();
    }
    let dx = ABSOLUTE_POS_X as i32 - radius;
    let dy = ABSOLUTE_POS_Y as i32 - radius;
    let distance = dx * dx + dy * dy;
    let x = impact[0] as i32 + dx;
    let y = impact[1] as i32 + dy;
    let inside = x >= 0 && y >= 0 && x < width as i32 && y < height as i32;
    if inside && distance <= radius * radius {
        let place = y as u32 * width + x as u32;
        let index = place as usize;
        let grain = mix(seed + place * 2654435761u32) & 511;
        if core_radius >= 0 && distance <= core_radius * core_radius {
            cells[index] = core | (grain << 8);
        } else {
            let material = cells[index] & 255;
            let thin = props[0];
            if props[material as usize * PROPS_STRIDE] < thin + 16 {
                cells[index] = shell | (grain << 8);
            }
        }

        // The wind grid is half the world each way, so the cell at the even
        // corner of each two-by-two block speaks for the block.
        if (x & 1) == 0 && (y & 1) == 0 && distance > 0 {
            let wind_w = (width + 1) / 2;
            let at = ((y as u32 / 2) * wind_w + x as u32 / 2) as usize * 2;
            let far = (distance as f32).sqrt();
            let force = push * (1.0 - distance as f32 / (radius * radius + 1) as f32) / far;
            let mut vx = wind[at] + force * dx as f32;
            let mut vy = wind[at + 1] + force * dy as f32;
            let speed = (vx * vx + vy * vy).sqrt();
            if speed > WIND_MAX {
                vx = vx * WIND_MAX / speed;
                vy = vy * WIND_MAX / speed;
            }
            wind[at] = vx;
            wind[at + 1] = vy;
        }
    }
}

/// Put one word in every cell of the grid: how a world is emptied, with the
/// word for still air at the ambient temperature.
#[cube(launch_unchecked)]
pub fn flood(cells: &mut [u32], width: u32, height: u32, word: u32) {
    if ABSOLUTE_POS_X < width && ABSOLUTE_POS_Y < height {
        cells[(ABSOLUTE_POS_Y * width + ABSOLUTE_POS_X) as usize] = word;
    }
}

/// Warm or cool a filled circle of the grid: the heat tool.
///
/// The circle is `radius` cells about `cx`, `cy`, and `push` is how much to
/// add in kelvin, which is negative to cool. It is strongest at the centre
/// and fades to nothing at the rim, like a gust, so a torch held still warms
/// a soft spot rather than a hard-edged disc. Every cell in the circle is
/// touched, the air included, and the result is held between nothing and the
/// hottest a cell can be. Only the temperature changes: the material, grain
/// and heading stay.
///
/// `width` and `height` are the world's.
#[cube(launch_unchecked)]
pub fn heat(cells: &mut [u32], width: u32, height: u32, cx: i32, cy: i32, radius: i32, push: i32) {
    let dx = ABSOLUTE_POS_X as i32 - radius;
    let dy = ABSOLUTE_POS_Y as i32 - radius;
    let distance = dx * dx + dy * dy;
    let x = cx + dx;
    let y = cy + dy;
    let inside = x >= 0 && y >= 0 && x < width as i32 && y < height as i32;
    if inside && distance <= radius * radius {
        let index = (y as u32 * width + x as u32) as usize;
        let cell = cells[index];
        let span = radius * radius + 1;
        let mut now = cell_kelvin(cell) as i32 + push * (span - distance) / span;
        if now < 0 {
            now = 0;
        }
        if now > TEMP_MAX as i32 {
            now = TEMP_MAX as i32;
        }
        cells[index] = (cell & BELOW_TEMP) | ((now as u32) << TEMP_SHIFT);
    }
}

/// Blow a gust into a filled circle of the wind field: the wind tool.
///
/// `push_x` and `push_y` are the velocity to add, in cells per tick. It is
/// strongest at the centre and fades to nothing at the rim, so a sweep leaves
/// a smooth puff of moving air rather than a hard-edged disc of it, and the
/// result is clamped to [`WIND_MAX`] so holding the tool still does not wind
/// the field up for ever.
///
/// `width` and `height` are the wind grid's, and the circle is `radius` wind
/// cells about `cx`, `cy`, which the host has already halved from the
/// brush's place in the world.
#[cube(launch_unchecked)]
pub fn gust(
    wind: &mut [f32],
    width: u32,
    height: u32,
    cx: i32,
    cy: i32,
    radius: i32,
    push_x: f32,
    push_y: f32,
) {
    let dx = ABSOLUTE_POS_X as i32 - radius;
    let dy = ABSOLUTE_POS_Y as i32 - radius;
    let distance = dx * dx + dy * dy;
    let x = cx + dx;
    let y = cy + dy;
    let inside = x >= 0 && y >= 0 && x < width as i32 && y < height as i32;
    if inside && distance <= radius * radius {
        let falloff = 1.0 - distance as f32 / (radius * radius + 1) as f32;
        let at = (y as u32 * width + x as u32) as usize * 2;
        let mut vx = wind[at] + push_x * falloff;
        let mut vy = wind[at + 1] + push_y * falloff;
        let speed = (vx * vx + vy * vy).sqrt();
        if speed > WIND_MAX {
            vx = vx * WIND_MAX / speed;
            vy = vy * WIND_MAX / speed;
        }
        wind[at] = vx;
        wind[at + 1] = vy;
    }
}

/// How open a cell with these flags is to the wind: not at all if nothing
/// passes through it, a fifth less than air if it gives way but has weight
/// of its own, as sand and water do, and wholly if it is air.
#[cube]
fn openness(flags: u32) -> f32 {
    let mut open = 0.0f32;
    if (flags & FLAG_PASSABLE) != 0 {
        open = 1.0f32;
        if (flags & FLAG_MOBILE) != 0 {
            open = 0.8f32;
        }
    }
    open
}

/// Carry the wind along by itself, and let it fade.
///
/// Every cell asks where the air now in it came from, one tick ago, and takes
/// the velocity that was there. Looking backwards like that, rather than pushing
/// each cell's velocity forwards, means the answer is always defined and never
/// blows up however fast the wind is. The place it lands between cells is read
/// by blending the four around it. What comes out is scaled by
/// [`WIND_DECAY`], so a gust dies away on its own.
///
/// A wind cell covers a two-by-two block of the grid, and is as open as the
/// most open of those four: if all of them are solid the cell has no wind in
/// it, if none is air but some are sand or water it loses a fifth of it a
/// tick, and if any is air the wind blows through it whole. Taking the most
/// open is what keeps the air over the surface of a heap or a floor as brisk
/// as it was when the wind was kept per cell, since a block on the surface
/// always has some air in it; a wall thinner than a wind cell can let some
/// wind through, but the brush never draws one. Damping it here is what makes
/// the pressure solve see a wall as something the air has to go round, and a
/// heap as something it mostly goes over, which is what gives the windward
/// face of a dune its updraft. The result is also held under [`WIND_MAX`],
/// since the swirl can otherwise wind an eddy up without limit.
///
/// A material with a draft in the props table warms the air: every tick, a
/// cell of it pushes the air over it upwards by that much, and a block takes
/// the strongest draft of its four. Fire and steam do. The pressure solve then
/// has to make room for that air above, so a plume stands in a column of
/// updraft that reaches well past the plume itself.
///
/// The air also carries a tint, which is carried along from `tint_src` into
/// `tint_dst` exactly as the wind is and fades by [`TINT_FADE`]. A block with
/// a tinting material in it ([`FLAG_TINT`]) is pulled a quarter of the way to
/// that material's colour every tick, so a plume of smoke stains the air it
/// sits in and the stain drifts off on whatever wind there is. The tint is
/// sRGB with its strength in the fourth component, and the colour is kept
/// multiplied by that strength, so blending and fading it are plain sums.
///
/// `width` and `height` are the wind grid's, `grid_w` and `grid_h` the
/// world's.
#[cube(launch_unchecked)]
pub fn flow(
    src: &[f32],
    dst: &mut [f32],
    cells: &[u32],
    props: &[u32],
    tint_src: &[f32],
    tint_dst: &mut [f32],
    width: u32,
    height: u32,
    grid_w: u32,
    grid_h: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    if x >= width || y >= height {
        terminate!();
    }
    let index = (y * width + x) as usize;

    // The block of the grid under this wind cell. The far column and row are
    // clamped, so a grid with an odd side reads its last cell twice rather
    // than reading past the edge.
    let gx0 = x * 2;
    let gy0 = y * 2;
    let gx1 = u32::min(gx0 + 1, grid_w - 1);
    let gy1 = u32::min(gy0 + 1, grid_h - 1);
    // How open the block is: as open as the most open of its four.
    let mut porosity = 0.0f32;
    let mut draft = 0u32;
    // The colour of a tinting material in the block, if there is one.
    let mut stain = 0u32;
    let mut stained = false;
    for corner in 0..4u32 {
        let mut cx = gx0;
        if (corner & 1) != 0 {
            cx = gx1;
        }
        let mut cy = gy0;
        if (corner & 2) != 0 {
            cy = gy1;
        }
        let row = (cells[(cy * grid_w + cx) as usize] & 255) as usize * PROPS_STRIDE;
        let flags = props[row + 1];
        porosity = f32::max(porosity, openness(flags));
        draft = u32::max(draft, props[row + 4]);
        if (flags & FLAG_TINT) != 0 {
            stain = props[row + 2];
            stained = true;
        }
    }

    if porosity == 0.0 {
        // Solid all through: no wind, and no tint to carry.
        dst[index * 2] = 0.0;
        dst[index * 2 + 1] = 0.0;
        tint_dst[index * 4] = 0.0;
        tint_dst[index * 4 + 1] = 0.0;
        tint_dst[index * 4 + 2] = 0.0;
        tint_dst[index * 4 + 3] = 0.0;
    } else {
        // Where this cell's air was a tick ago, in wind cells from the corner
        // of the world, then in index units where the centre of cell `i` sits
        // at `i`. The velocity is in grid cells per tick and a wind cell is
        // two of those across, so it is halved on the way.
        let here_x = src[index * 2];
        let here_y = src[index * 2 + 1];
        let sx = clamp(x as f32 - here_x * 0.5, 0.0, width as f32 - 1.0);
        let sy = clamp(y as f32 - here_y * 0.5, 0.0, height as f32 - 1.0);
        let fx = sx.floor();
        let fy = sy.floor();
        let tx = sx - fx;
        let ty = sy - fy;
        let x0 = fx as u32;
        let y0 = fy as u32;
        let x1 = u32::min(x0 + 1, width - 1);
        let y1 = u32::min(y0 + 1, height - 1);
        // The four wind cells it landed between.
        let at00 = (y0 * width + x0) as usize;
        let at10 = (y0 * width + x1) as usize;
        let at01 = (y1 * width + x0) as usize;
        let at11 = (y1 * width + x1) as usize;

        let x00 = src[at00 * 2];
        let y00 = src[at00 * 2 + 1];
        let x01 = src[at01 * 2];
        let y01 = src[at01 * 2 + 1];
        let top_x = x00 + (src[at10 * 2] - x00) * tx;
        let top_y = y00 + (src[at10 * 2 + 1] - y00) * tx;
        let low_x = x01 + (src[at11 * 2] - x01) * tx;
        let low_y = y01 + (src[at11 * 2 + 1] - y01) * tx;
        let scale = WIND_DECAY * porosity;
        let mut vx = (top_x + (low_x - top_x) * ty) * scale;
        let mut vy = (top_y + (low_y - top_y) * ty) * scale;
        // Hot air rises: up is negative, since rows count downwards.
        vy -= draft as f32 * 0.01;
        let speed = (vx * vx + vy * vy).sqrt();
        if speed > WIND_MAX {
            vx = vx * WIND_MAX / speed;
            vy = vy * WIND_MAX / speed;
        }
        dst[index * 2] = vx;
        dst[index * 2 + 1] = vy;

        // The tint comes from the same place the air did, blended the same
        // way.
        let wa = (1.0 - tx) * (1.0 - ty) * TINT_FADE;
        let wb = tx * (1.0 - ty) * TINT_FADE;
        let wc = (1.0 - tx) * ty * TINT_FADE;
        let wd = tx * ty * TINT_FADE;
        let mut r = tint_src[at00 * 4] * wa
            + tint_src[at10 * 4] * wb
            + tint_src[at01 * 4] * wc
            + tint_src[at11 * 4] * wd;
        let mut g = tint_src[at00 * 4 + 1] * wa
            + tint_src[at10 * 4 + 1] * wb
            + tint_src[at01 * 4 + 1] * wc
            + tint_src[at11 * 4 + 1] * wd;
        let mut b = tint_src[at00 * 4 + 2] * wa
            + tint_src[at10 * 4 + 2] * wb
            + tint_src[at01 * 4 + 2] * wc
            + tint_src[at11 * 4 + 2] * wd;
        let mut strength = tint_src[at00 * 4 + 3] * wa
            + tint_src[at10 * 4 + 3] * wb
            + tint_src[at01 * 4 + 3] * wc
            + tint_src[at11 * 4 + 3] * wd;
        if stained {
            // A quarter of the way to the material's colour at full strength.
            r = r + ((stain & 255) as f32 / 255.0 - r) * 0.25;
            g = g + (((stain >> 8) & 255) as f32 / 255.0 - g) * 0.25;
            b = b + (((stain >> 16) & 255) as f32 / 255.0 - b) * 0.25;
            strength = strength + (1.0 - strength) * 0.25;
        }
        tint_dst[index * 4] = r;
        tint_dst[index * 4 + 1] = g;
        tint_dst[index * 4 + 2] = b;
        tint_dst[index * 4 + 3] = strength;
    }
}

/// Half a relaxation sweep towards the pressure that would make the wind
/// incompressible: each cell of one colour takes the average of its
/// neighbours, less the divergence measured there.
///
/// The cells are coloured like a chessboard, and one launch does the red
/// ones, the next the black. A cell's four neighbours are all the other
/// colour, so a pass never reads a cell it is writing and the solve can work
/// in one buffer, and each pass sees the fresh answers the pass before it
/// left, which is what makes this Gauss-Seidel rather than Jacobi and gets it
/// there in about half the passes. The host runs [`PRESSURE_SWEEPS`] sweeps of
/// the pair a tick, starting from the last tick's answer, and the wind changes
/// little between ticks, so it keeps up. Beyond the edge of the world the
/// pressure is taken to match the edge cell, which is what stops air from being
/// pushed out through it.
///
/// The divergence, how much air each cell is gaining or losing, is measured
/// here as well rather than in a pass of its own: the first sweep of a tick
/// works it out from the wind for the cells it visits and keeps it in `div`,
/// and the sweeps after that read it back. Positive means more is flowing out
/// than in; beyond the edge of the world the air stands still, so an edge cell
/// sees zero on that side.
///
/// `width` and `height` are the wind grid's. `carry` scales what is read,
/// which is the same as scaling the guess the step starts from: the host
/// passes [`PRESSURE_CARRY`] for the first pass of a tick and one for the
/// rest, so the previous tick's answer is leant on but not for ever. `colour`
/// is which colour this pass is, and `fresh` is set for the two passes of the
/// first sweep, which measure the divergence.
///
/// The launch is half a row wide, since each pass touches every other cell.
#[cube(launch_unchecked)]
pub fn pressure(
    pressure: &mut [f32],
    div: &mut [f32],
    wind: &[f32],
    width: u32,
    height: u32,
    carry: f32,
    colour: u32,
    fresh: u32,
) {
    let y = ABSOLUTE_POS_Y;
    // Every other cell along the row, starting one further in on the rows
    // where this colour does.
    let x = ABSOLUTE_POS_X * 2 + ((y + colour) & 1);
    if x >= width || y >= height {
        terminate!();
    }
    let index = (y * width + x) as usize;
    let across = width as usize;

    let mut divergence = div[index];
    if fresh == 1 {
        let mut left = 0.0f32;
        if x > 0 {
            left = wind[(index - 1) * 2];
        }
        let mut right = 0.0f32;
        if x + 1 < width {
            right = wind[(index + 1) * 2];
        }
        let mut up = 0.0f32;
        if y > 0 {
            up = wind[(index - across) * 2 + 1];
        }
        let mut down = 0.0f32;
        if y + 1 < height {
            down = wind[(index + across) * 2 + 1];
        }
        divergence = 0.5 * (right - left + down - up);
        div[index] = divergence;
    }

    let here = pressure[index];
    let mut left = here;
    if x > 0 {
        left = pressure[index - 1];
    }
    let mut right = here;
    if x + 1 < width {
        right = pressure[index + 1];
    }
    let mut up = here;
    if y > 0 {
        up = pressure[index - across];
    }
    let mut down = here;
    if y + 1 < height {
        down = pressure[index + across];
    }
    pressure[index] = ((left + right + up + down) * carry - divergence) * 0.25;
}

/// Take the pressure gradient out of the wind, which leaves it incompressible:
/// air that was piling up somewhere now flows round instead. This is the step
/// that turns a stamped puff into a gust with eddies at its edges.
///
/// Solid blocks are zeroed again here, and sand and water damped again, since
/// the gradient can point into one. It works in place: a cell only ever reads
/// its own wind, so nothing can see a neighbour half done, and the live wind
/// stays in the one buffer, the way the live grid does.
///
/// `width` and `height` are the wind grid's, `grid_w` and `grid_h` the
/// world's.
#[cube(launch_unchecked)]
pub fn project(
    wind: &mut [f32],
    pressure: &[f32],
    cells: &[u32],
    props: &[u32],
    width: u32,
    height: u32,
    grid_w: u32,
    grid_h: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    if x >= width || y >= height {
        terminate!();
    }
    let index = (y * width + x) as usize;
    let across = width as usize;

    // The block of the grid under this wind cell, as open as its most open
    // cell, the way `flow` reads it.
    let gx0 = x * 2;
    let gy0 = y * 2;
    let gx1 = u32::min(gx0 + 1, grid_w - 1);
    let gy1 = u32::min(gy0 + 1, grid_h - 1);
    let mut porosity = 0.0f32;
    for corner in 0..4u32 {
        let mut cx = gx0;
        if (corner & 1) != 0 {
            cx = gx1;
        }
        let mut cy = gy0;
        if (corner & 2) != 0 {
            cy = gy1;
        }
        let row = (cells[(cy * grid_w + cx) as usize] & 255) as usize * PROPS_STRIDE;
        porosity = f32::max(porosity, openness(props[row + 1]));
    }

    if porosity == 0.0 {
        wind[index * 2] = 0.0;
        wind[index * 2 + 1] = 0.0;
    } else {
        let here = pressure[index];
        let mut left = here;
        if x > 0 {
            left = pressure[index - 1];
        }
        let mut right = here;
        if x + 1 < width {
            right = pressure[index + 1];
        }
        let mut up = here;
        if y > 0 {
            up = pressure[index - across];
        }
        let mut down = here;
        if y + 1 < height {
            down = pressure[index + across];
        }
        let vx = wind[index * 2];
        let vy = wind[index * 2 + 1];
        wind[index * 2] = (vx - 0.5 * (right - left)) * porosity;
        wind[index * 2 + 1] = (vy - 0.5 * (down - up)) * porosity;
    }
}

/// How fast the air at wind cell `cx`, `cy` is spinning: the curl of the
/// wind, which is the difference of the wind either side of the cell.
/// Positive is clockwise on screen. Beyond the edge of the world the air
/// stands still, and a cell outside it is not spinning.
#[cube]
fn spin(wind: &[f32], cx: i32, cy: i32, width: u32, height: u32) -> f32 {
    let mut curl = 0.0f32;
    if cx >= 0 && cy >= 0 && cx < width as i32 && cy < height as i32 {
        let at = (cy as u32 * width + cx as u32) as usize;
        let across = width as usize;
        let mut wl = 0.0f32;
        if cx > 0 {
            wl = wind[(at - 1) * 2 + 1];
        }
        let mut wr = 0.0f32;
        if cx + 1 < width as i32 {
            wr = wind[(at + 1) * 2 + 1];
        }
        let mut wu = 0.0f32;
        if cy > 0 {
            wu = wind[(at - across) * 2];
        }
        let mut wd = 0.0f32;
        if cy + 1 < height as i32 {
            wd = wind[(at + across) * 2];
        }
        curl = 0.5 * ((wr - wl) - (wd - wu));
    }
    curl
}

/// Wind the eddies up: vorticity confinement.
///
/// Carrying the wind along on a grid smears it, and what it smears away first
/// is the spin, so a gust that ought to curl over into eddies just fades into a
/// smooth drift instead. This puts the spin back. Each cell looks for where the
/// air nearby is spinning hardest and pushes its own wind round that centre, by
/// [`SWIRL`] times how hard it is spinning itself. It is the standard trick,
/// and the one sandspiel's fluid leans on for its look.
///
/// How fast the air is spinning is measured here too rather than in a pass of
/// its own: this needs it at the cell and its four neighbours, which is a
/// handful of reads from cells that are in cache anyway against the buffer
/// round trip a separate pass would cost. See [`spin`].
///
/// Reads `src` and writes `dst`, since a cell looks at its neighbours' wind
/// and could otherwise see one half-written. `width` and `height` are the
/// wind grid's.
///
/// The tint the air carries goes across from `tint_src` to `tint_dst`
/// unchanged, so that it is in the other buffer of its pair ready for
/// [`flow`] to carry it back, the way the wind is.
#[cube(launch_unchecked)]
pub fn swirl(
    src: &[f32],
    dst: &mut [f32],
    tint_src: &[f32],
    tint_dst: &mut [f32],
    width: u32,
    height: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    if x >= width || y >= height {
        terminate!();
    }
    let index = (y * width + x) as usize;
    let cx = x as i32;
    let cy = y as i32;

    // The spin here, and how hard it is spinning at each neighbour.
    let here = spin(src, cx, cy, width, height);
    let left = spin(src, cx - 1, cy, width, height).abs();
    let right = spin(src, cx + 1, cy, width, height).abs();
    let up = spin(src, cx, cy - 1, width, height).abs();
    let down = spin(src, cx, cy + 1, width, height).abs();

    // Which way the spin gets stronger, as a unit vector, then turned a
    // quarter turn so the push goes round the centre rather than into it.
    let gx = 0.5 * (right - left);
    let gy = 0.5 * (down - up);
    let size = (gx * gx + gy * gy).sqrt() + 0.0001;
    let push = SWIRL * here / size;
    dst[index * 2] = src[index * 2] + push * gy;
    dst[index * 2 + 1] = src[index * 2 + 1] - push * gx;
    tint_dst[index * 4] = tint_src[index * 4];
    tint_dst[index * 4 + 1] = tint_src[index * 4 + 1];
    tint_dst[index * 4 + 2] = tint_src[index * 4 + 2];
    tint_dst[index * 4 + 3] = tint_src[index * 4 + 3];
}

/// Still the weather: no wind, no tint in the air, and no pressure left over
/// to push the still air about to suit a wind that is no longer there.
///
/// `width` and `height` are the wind grid's.
#[cube(launch_unchecked)]
pub fn still(wind: &mut [f32], tint: &mut [f32], pressure: &mut [f32], width: u32, height: u32) {
    if ABSOLUTE_POS_X < width && ABSOLUTE_POS_Y < height {
        let index = (ABSOLUTE_POS_Y * width + ABSOLUTE_POS_X) as usize;
        wind[index * 2] = 0.0;
        wind[index * 2 + 1] = 0.0;
        tint[index * 4] = 0.0;
        tint[index * 4 + 1] = 0.0;
        tint[index * 4 + 2] = 0.0;
        tint[index * 4 + 3] = 0.0;
        pressure[index] = 0.0;
    }
}
