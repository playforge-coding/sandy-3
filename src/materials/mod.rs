//! The material system.
//!
//! Each material lives in **its own file** (`sand.rs`, `stone.rs`, …) and
//! contributes two things: a [`MaterialInfo`] describing what it is, and
//! (optionally) a few [`Rule`]s describing what it turns into when it touches
//! something else. [`table`] collects them, in id order.
//!
//! # Where the behaviour went
//!
//! In a CPU falling-sand engine a material is a trait object with an `update`
//! method. That does not survive the trip to a GPU: the whole grid is stepped by
//! one compute kernel, and a kernel cannot call back into Rust. So a material
//! here is *data*, and the kernels in [`crate::kernels`] are the one piece of
//! logic that reads it. [`MaterialInfo::density`] and the flags decide how a cell
//! moves; the [`Rule`] table decides what it becomes. Neither kernel mentions
//! sand or water by name.
//!
//! Adding a material is therefore still a new file and one line in [`table`] —
//! with no kernel change at all, as long as the existing properties can describe
//! it.
//!
//! The same goes for a material a plugin adds while the game is running: it is
//! one more row in a [`Registry`], which starts out as the built-in tables and
//! is what the host uploads to the GPU. See [`crate::plugins`].
//!
//! # Adding a new material
//!
//! 1. Create `src/materials/<name>.rs` (copy `sand.rs` or `stone.rs`).
//! 2. `mod <name>;` it below.
//! 3. Add it to [`table`].

mod empty;
mod lava;
mod sand;
mod soil;
mod stone;
mod water;

/// A material identifier. `0` is always [`EMPTY`]; every other value indexes
/// into the table built by [`table`].
pub type MaterialId = u8;

/// How many materials there can be, built in and from plugins together. A cell
/// keeps its material in eight bits, so this is as many as an id can name.
pub const MAX_MATERIALS: usize = 256;

/// The empty cell (air / nothing). Always id `0`.
pub const EMPTY: MaterialId = 0;
/// Named ids for the built-in materials. The rules and the picker's default
/// refer to some of them; the rest are here so the set is complete and the
/// tests can name them. These must match the positions in [`table`]. The
/// number keys in [`crate::app`] pick by id directly, so a plugin material
/// gets a key too.
pub const SAND: MaterialId = 1;
pub const STONE: MaterialId = 2;
pub const WATER: MaterialId = 3;
pub const LAVA: MaterialId = 4;
#[allow(dead_code)]
pub const SOIL: MaterialId = 5;

/// A material's static properties: everything the movement kernel needs to push
/// a cell around, and everything the renderer needs to colour it.
#[derive(Clone, Copy)]
pub struct MaterialInfo {
    /// Human-readable name, shown in the material picker.
    pub name: &'static str,
    /// Base colour, RGB, 0–255.
    pub color: [u8; 3],
    /// Per-cell brightness jitter (0 = flat). Gives powders a grainy look.
    pub jitter: u8,
    /// Where this material sits in the up/down ordering. A `mobile` cell sinks
    /// past any `passable` cell that is lighter than it, which is the single
    /// rule behind sand falling through air, sand sinking through water, and
    /// water floating on lava. Air is [`AIR_DENSITY`]; anything below that rises
    /// instead of falling, and anything less than 16 above it sinks into the
    /// air only slowly, the way a heavy gas settles.
    pub density: u8,
    /// Whether this material moves under its own weight. False for air and for
    /// solids, which is what keeps a hillside of soil standing.
    pub mobile: bool,
    /// Whether another material can displace this one. False for solids; true
    /// for air and for everything that flows.
    pub passable: bool,
    /// Whether this material flows sideways to find its own level. Powders pile
    /// up; liquids do not.
    pub liquid: bool,
    /// How readily a liquid creeps sideways, and rolls off a heap of itself,
    /// 0–255 — its runniness. Water is at the top of the range and levels off
    /// as fast as it can move; lava is near the bottom, heaps into mounds and
    /// oozes. The built-in liquids follow their real viscosity on a log scale:
    /// every tenfold rise in viscosity halves it, counting down from water.
    /// Ignored unless `liquid`.
    pub spread: u8,
    /// Whether a gust can shove this material about. Only loose, light things
    /// ride the wind; a packed hillside does not. Ignored unless `mobile`.
    pub windborne: bool,
    /// Whether this material emits light. Glowing cells are picked up by the
    /// renderer's bloom pass, which is what gives lava its halo.
    pub glow: bool,
    /// The updraft a cell of this material gives the air it sits in, every
    /// tick, in hundredths of a cell per tick. Zero for nearly everything.
    /// Fire and steam warm the air, so a plume of either pushes upwards on the
    /// wind field and stands in its own updraft, which is what lifts loose
    /// sand it passes over. Read by [`crate::kernels::flow`].
    pub draft: u8,
    /// Whether the air this material sits in takes on its colour. The tint
    /// rides along with the wind and fades as it goes, and the haze that shows
    /// moving air is drawn in it, so the updraft over a plume of smoke, and
    /// whatever gust carries it off, is smoky rather than dusty. Read by
    /// [`crate::kernels::flow`].
    pub tint: bool,
    /// Whether this material is left out of the picker and the number keys.
    /// For an in-between state that only ever exists because another material
    /// produces it, and that would make no sense painted on its own.
    pub hidden: bool,
    /// The temperature this material is at when left to itself, in degrees
    /// Celsius, or `None` for whatever the air is. A cell is painted at this,
    /// and `hold` says how hard it pulls back to it afterwards. Lava and fire
    /// are hot; nearly everything else has no temperature of its own and
    /// takes whatever heat it is given.
    pub temperature: Option<i16>,
    /// How hard a cell pulls back to its `temperature` every tick, from 0
    /// to 255. Zero is not at all: the cell takes whatever heat its
    /// neighbours give it, and loses it again only slowly, drifting back to
    /// the world's temperature and not its own (see
    /// [`crate::kernels::LEAK_SHIFT`]). 255 is pinned there, a source of
    /// heat that nothing can cool. Lava and fire hold firmly without being
    /// pinned, so they warm what is round them for as long as they are left
    /// alone, and something cold enough still cools them. The air has a
    /// little, so the world drifts back to its ambient temperature.
    pub hold: u8,
    /// How readily heat passes between a cell of this and its neighbours,
    /// 0–255. The exchange between two cells goes at the lower of their two
    /// values, so a poor conductor insulates whatever it touches. Water and
    /// the acids are good conductors, rock is middling, wood is poor. Read by
    /// [`crate::kernels::react`].
    pub conduct: u8,
}

/// The temperature a world is at by default, in degrees Celsius: what the air
/// pulls back to, and what everything without a temperature of its own is
/// painted at. A world can set its own; see [`crate::plugins`].
pub const AMBIENT: f32 = 20.0;

/// The density of an empty cell. It is an ordinary value in the same ordering as
/// everything else, so a material lighter than this floats up through the air on
/// exactly the rule that makes a heavier one fall through it.
pub const AIR_DENSITY: u8 = 20;

/// What a cell turns into when something is next to it.
///
/// Every reaction is written from *one* cell's point of view: "a cell of `actor`
/// that can see a `trigger` next to it becomes `product`". A two-sided reaction
/// is two rules, one for each participant, which is what lets the kernel decide
/// a cell's next material by looking only at its own neighbourhood — no cell
/// ever writes to another, so the whole grid can react at once.
#[derive(Clone, Copy)]
pub struct Rule {
    /// The material this rule applies to.
    pub actor: MaterialId,
    /// The neighbouring material that sets it off, or `None` for a rule that
    /// needs no neighbour and fires on temperature alone.
    pub trigger: Option<MaterialId>,
    /// What the actor becomes.
    pub product: MaterialId,
    /// Which neighbours count (see [`Look`]).
    pub look: Look,
    /// Rarity: the reaction fires with probability `1/chance` per tick, so a
    /// larger number makes it creep rather than happen at once. `1` is instant.
    pub chance: u32,
    /// Only fire when the cell is hotter than this, in degrees Celsius.
    pub above: Option<i16>,
    /// Only fire when the cell is colder than this, in degrees Celsius.
    pub below: Option<i16>,
}

impl Rule {
    /// A rule set off by a neighbour, at any temperature: the kind every
    /// rule was before there was a temperature.
    pub const fn contact(
        actor: MaterialId,
        trigger: MaterialId,
        product: MaterialId,
        look: Look,
        chance: u32,
    ) -> Self {
        Rule {
            actor,
            trigger: Some(trigger),
            product,
            look,
            chance,
            above: None,
            below: None,
        }
    }

    /// Whether this rule and `other` are the same rule as far as replacing
    /// goes: the same actor, set off by the same thing, looking the same way.
    fn same_slot(&self, other: &Rule) -> bool {
        self.actor == other.actor
            && self.trigger == other.trigger
            && self.look == other.look
            && self.above == other.above
            && self.below == other.below
    }
}

/// Which neighbouring cells a [`Rule`] inspects.
///
/// [`crate::kernels::react`] implements all four, so a new material can reach
/// for whichever one it needs without touching the kernel. The built-in rules
/// only use [`Look::Ortho`]; plugins pick any of them by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Look {
    /// The four orthogonal neighbours: up, down, left, right.
    Ortho = 0,
    /// All eight neighbours, diagonals included.
    Around = 1,
    /// The cell directly above.
    Above = 2,
    /// The cell directly below.
    Below = 3,
}

/// ===================== ADD NEW BUILT-IN MATERIALS HERE =====================
/// The position here is the material's id, so keep `Empty` first and do not
/// reorder existing entries (the reaction rules and the key bindings refer to
/// materials by id).
pub fn table() -> Vec<MaterialInfo> {
    vec![
        empty::INFO, // id 0
        sand::INFO,  // id 1
        stone::INFO, // id 2
        water::INFO, // id 3
        lava::INFO,  // id 4
        soil::INFO,  // id 5
    ]
}

/// Every reaction in the world, gathered from the materials that declare them.
/// The kernel takes the first rule that both matches and wins its dice roll,
/// so where two rules for one pair look different ways, the one that looks
/// at fewer neighbours goes first; none of the built-in ones overlap.
pub fn rules() -> Vec<Rule> {
    let mut rules = Vec::new();
    rules.extend_from_slice(water::RULES);
    rules.extend_from_slice(lava::RULES);
    rules
}

impl MaterialInfo {
    /// Whether this material appears in the picker, and can therefore be
    /// painted by hand. Everything can but a [`hidden`](Self::hidden) one.
    pub fn pickable(&self) -> bool {
        !self.hidden
    }
}

/// Every material and every rule the world currently knows about: the built-in
/// tables, plus whatever plugins have added since. This is what the host turns
/// into the GPU tables, so a change here followed by
/// [`crate::sim::Simulation::set_tables`] is a change in the world.
///
/// Materials are only ever added or changed in place, never removed, because a
/// material's id is its position and the cells already in the world refer to
/// it by that number.
#[derive(Clone)]
pub struct Registry {
    materials: Vec<MaterialInfo>,
    rules: Vec<Rule>,
}

impl Registry {
    /// The built-in materials and rules, and nothing else.
    pub fn builtin() -> Self {
        Registry {
            materials: table(),
            rules: rules(),
        }
    }

    /// Every material, in id order.
    pub fn materials(&self) -> &[MaterialInfo] {
        &self.materials
    }

    /// Every reaction, in no particular order.
    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }

    /// The material called `name`, ignoring case. Plugins refer to materials
    /// by name, including the built-in ones.
    pub fn find(&self, name: &str) -> Option<MaterialId> {
        self.materials
            .iter()
            .position(|info| info.name.eq_ignore_ascii_case(name))
            .map(|id| id as MaterialId)
    }

    /// Add a material, or if one with the same name already exists, replace its
    /// properties and keep its id. Replacing is what makes dropping a plugin on
    /// the window a second time a reload rather than a duplicate, and it is
    /// also how a plugin can retune a built-in material.
    pub fn add_material(&mut self, info: MaterialInfo) -> Result<MaterialId, String> {
        if let Some(id) = self.find(info.name) {
            self.materials[id as usize] = info;
            return Ok(id);
        }
        if self.materials.len() >= MAX_MATERIALS {
            return Err(format!(
                "no room for '{}': there can only be {MAX_MATERIALS} materials",
                info.name
            ));
        }
        self.materials.push(info);
        Ok((self.materials.len() - 1) as MaterialId)
    }

    /// Add a reaction. Rules are tried in the order they were added, and a
    /// rule for the same actor, trigger, look and temperature range replaces
    /// the old one and goes to the end of that order. So a pair can have one
    /// rule per way of looking, a plugin can retune a built-in rule, and one
    /// that adds a narrower rule for a pair can register the wider one again
    /// after it to make sure its own is tried first.
    pub fn add_rule(&mut self, rule: Rule) {
        self.rules.retain(|old| !old.same_slot(&rule));
        self.rules.push(rule);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn powder(name: &'static str) -> MaterialInfo {
        MaterialInfo { name, ..sand::INFO }
    }

    #[test]
    fn the_builtin_ids_match_the_named_constants() {
        let registry = Registry::builtin();
        assert_eq!(registry.find("Empty"), Some(EMPTY));
        assert_eq!(registry.find("sand"), Some(SAND));
        assert_eq!(registry.find("STONE"), Some(STONE));
        assert_eq!(registry.find("Water"), Some(WATER));
        assert_eq!(registry.find("Lava"), Some(LAVA));
        assert_eq!(registry.find("Soil"), Some(SOIL));
        assert_eq!(registry.find("Acid"), None);
    }

    #[test]
    fn a_new_material_gets_the_next_id_and_the_same_name_keeps_it() {
        let mut registry = Registry::builtin();
        let first = registry.materials().len() as MaterialId;
        let ash = registry.add_material(powder("Ash")).unwrap();
        assert_eq!(ash, first);

        let recoloured = MaterialInfo {
            color: [1, 2, 3],
            ..powder("ash")
        };
        assert_eq!(registry.add_material(recoloured).unwrap(), ash);
        assert_eq!(registry.materials().len() as MaterialId, first + 1);
        assert_eq!(registry.materials()[ash as usize].color, [1, 2, 3]);
    }

    #[test]
    fn the_registry_stops_at_the_last_id_a_cell_can_hold() {
        let mut registry = Registry::builtin();
        while registry.materials().len() < MAX_MATERIALS {
            let name: &'static str = format!("m{}", registry.materials().len()).leak();
            registry.add_material(powder(name)).unwrap();
        }
        assert!(registry.add_material(powder("one too many")).is_err());
    }

    #[test]
    fn a_rule_for_the_same_pair_and_look_replaces_the_old_one_and_goes_last() {
        let mut registry = Registry::builtin();
        let before = registry.rules().len();
        registry.add_rule(Rule::contact(WATER, LAVA, SAND, Look::Ortho, 3));
        assert_eq!(registry.rules().len(), before);
        let last = registry.rules().last().unwrap();
        assert_eq!((last.actor, last.trigger), (WATER, Some(LAVA)));
        assert_eq!(last.product, SAND);
        assert_eq!(last.chance, 3);

        // The same pair looking another way is a rule of its own.
        registry.add_rule(Rule::contact(WATER, LAVA, SOIL, Look::Below, 1));
        assert_eq!(registry.rules().len(), before + 1);

        registry.add_rule(Rule::contact(SAND, WATER, SOIL, Look::Below, 1));
        assert_eq!(registry.rules().len(), before + 2);
    }

    #[test]
    fn temperature_rules_for_one_material_are_told_apart_by_their_range() {
        // Water boiling and water freezing are both rules with no trigger,
        // so the range has to be part of what makes a rule the same one.
        let mut registry = Registry::builtin();
        let before = registry.rules().len();
        let thermal = |above, below, product| Rule {
            actor: WATER,
            trigger: None,
            product,
            look: Look::Ortho,
            chance: 1,
            above,
            below,
        };
        registry.add_rule(thermal(Some(100), None, SAND));
        registry.add_rule(thermal(None, Some(0), STONE));
        assert_eq!(registry.rules().len(), before + 2);

        // The same range again replaces.
        registry.add_rule(thermal(Some(100), None, SOIL));
        assert_eq!(registry.rules().len(), before + 2);
        let boil = registry
            .rules()
            .iter()
            .find(|rule| rule.above == Some(100))
            .unwrap();
        assert_eq!(boil.product, SOIL);
    }
}
