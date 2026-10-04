//! Water — a runny liquid. Falls, tumbles, and spreads fast to find its level.
//!
//! The one thing water does beyond flowing is quench lava. That is written here
//! as a rule rather than as code: a water cell that can see lava next to it
//! becomes stone. Lava says the mirror image of this in `lava.rs`, and between
//! them the pair turns to rock wherever the two meet.

use super::{LAVA, Look, MaterialInfo, Rule, STONE, WATER};

pub const INFO: MaterialInfo = MaterialInfo {
    name: "Water",
    color: [64, 120, 220],
    jitter: 16,
    // Lighter than lava, so it floats on top of it, and lighter than sand, so
    // sand sinks straight through.
    density: 130,
    mobile: true,
    passable: true,
    liquid: true,
    // As runny as a liquid can be: it levels off as fast as it can move.
    spread: 255,
    // A pond is not blown about grain by grain. A stiff gust still shoves the
    // surface, because the movement kernel lets wind push any mobile cell; this
    // flag is about the loose, airborne materials that ride a breeze.
    windborne: false,
    glow: false,
    draft: 0,
    tint: false,
    hidden: false,
    // A good conductor, so a pond warms through evenly from whatever is
    // heating it, and keeps its heat once it has it.
    temperature: None,
    hold: 0,
    conduct: 160,
};

pub const RULES: &[Rule] = &[Rule::contact(WATER, LAVA, STONE, Look::Ortho, 1)];
