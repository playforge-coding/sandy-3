//! Lava — a sluggish, glowing liquid.
//!
//! Same motion as water with a far lower `spread`. Molten basalt is something
//! like a hundred thousand times as thick as water, so it barely creeps
//! sideways and only now and then slumps off its own heap: poured, it builds a
//! mound, and on a slope it oozes down rather than running. It is quenched by
//! water on contact: see the matching rule in `water.rs` for the other half of
//! that reaction. With the built-in plugins loaded, `blacksand.js` retunes
//! this half so the quench leaves loose black sand rather than stone.
//!
//! It also sets on its own when something cools it far enough, without any
//! water: under the Frost tool, or at the thin edge of a splash on cold
//! rock. That leaves stone, hot at first.

use super::{LAVA, Look, MaterialInfo, Rule, STONE, WATER};

pub const INFO: MaterialInfo = MaterialInfo {
    name: "Lava",
    color: [207, 70, 24],
    jitter: 36,
    // Denser than water and acid, so it sinks below both. The same as sand,
    // near enough as it is in life, where a grain of quartz and molten basalt
    // are within a few percent of each other: neither sinks through the
    // other, so sand poured on a pool piles up on it and a flow over a dune
    // rides over the top.
    density: 180,
    mobile: true,
    passable: true,
    liquid: true,
    // Very thick. `spread` halves for every tenfold rise in viscosity,
    // counting down from water's 255, and lava is about five tenfolds past
    // water.
    spread: 8,
    windborne: false,
    // Molten: flagged for the renderer's bloom pass, which gives it its halo.
    glow: true,
    draft: 0,
    tint: false,
    hidden: false,
    // Molten basalt, and held there firmly but not pinned: a pool left alone
    // is a source of heat that never runs down, so the rock around it warms
    // through and anything it touches is heated for as long as it stays, but
    // the Frost tool takes heat away faster than the hold puts it back, and
    // so does cold rock from a splash only a cell or two thick. A pool
    // stays molten even in a world a hundred below. What it makes when it
    // is quenched comes away at its temperature and cools from there.
    temperature: Some(1100),
    hold: 24,
    conduct: 96,
};

/// Where lava sets, in degrees Celsius. Basalt is solid by about this.
const SETS_BELOW: i16 = 700;

pub const RULES: &[Rule] = &[
    Rule::contact(LAVA, WATER, STONE, Look::Ortho, 1),
    // Cooled below its setting point it turns to stone where it lies, still
    // hot, a few cells at a time so that a crust grows over it and is not
    // stamped on.
    Rule {
        actor: LAVA,
        trigger: None,
        product: STONE,
        look: Look::Ortho,
        chance: 4,
        above: None,
        below: Some(SETS_BELOW),
    },
];
