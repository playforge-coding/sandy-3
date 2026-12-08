//! JavaScript plugins: scripts that add materials, brushes, tools, worlds
//! and events while the game runs.
//!
//! A plugin is one `.js` file. Dropped on the window, left in the `plugins`
//! folder next to where the game is run from, or compiled in as one of
//! [`BUILTIN`], it is run once as a module with a `sandy` object in scope, and
//! whatever it registers through that object is in the game from then on. A
//! material is a row in the [`Registry`] that
//! [`crate::sim::Simulation::set_tables`] then uploads, a brush or a tool is a
//! function the app calls every frame the mouse is held with it selected, a
//! world is a function that paints a whole landscape when the panel asks for
//! it, and an event is a function called before every tick of the world,
//! which is how something a click set off goes on happening after the mouse
//! is let go: a meteor on its way down, a wave crossing the world.
//!
//! # What a script sees
//!
//! ```js
//! const acid = sandy.material({
//!     name: "Acid", color: [120, 230, 60], density: 120,
//!     mobile: true, liquid: true, spread: 200, glow: true,
//! });
//! sandy.rule({ actor: "Stone", trigger: acid, product: "Empty",
//!              look: "around", chance: 6 });
//! sandy.brush({ name: "Dot", onDrag: (t) => {
//!     sandy.paint(t.x, t.y, 0, t.material);
//! } });
//! sandy.tool({ name: "Fan", key: "N", onDrag: (t) => {
//!     sandy.wind(t.x, t.y, 30, 0, -4);
//! } });
//! sandy.world({ name: "Flat", generate: (w) => {
//!     const hills = sandy.noise({ seed: w.seed, frequency: 0.01, octaves: 4 });
//!     for (let x = 0; x < w.width; x++) {
//!         const top = w.height * 0.6 - hills.at(x, 0) * 40;
//!         w.fill(x, top, x, w.height - 1, "Soil");
//!     }
//! } });
//! sandy.rule({ actor: "Water", above: 100, product: "Steam" });
//! sandy.event({ name: "Drip", onTick: (e) => {
//!     if (e.tick % 60 === 0) sandy.paint(100, 0, 1, "Water");
//! } });
//! sandy.find("Water")                   // an id, or undefined
//! sandy.paint(x, y, radius, material)   // material is a name or an id
//! sandy.fill(x0, y0, x1, y1, material)  // a rectangle
//! sandy.fill(x0, y0, x1, y1, "Water", ["Empty", "Leaves"])  // over those only
//! sandy.fill(x0, y0, x1, y1, "Water", { below: [[x0, y0], [x1, y1]] })  // a slope
//! sandy.wind(x, y, radius, dvx, dvy)
//! sandy.heat(x, y, radius, degrees)     // negative cools
//! sandy.ground({ through: ["Wood"] }, (ground) => { ... })
//! sandy.shoot({ from: [x0, y0], to: [x1, y1], head: "Stone", blast: 20 })
//! sandy.noise({ seed: 1, frequency: 0.01, octaves: 4 })
//! sandy.width, sandy.height             // the grid, in cells
//! ```
//!
//! Materials, brushes, tools, worlds and events go by name. Registering a
//! name that already exists replaces the old entry in place, which is what
//! makes dropping a file on the window a second time a reload, and lets a
//! plugin retune a built-in material or brush. Each load is a module of its
//! own, so a `const` at the top of a plugin does not clash with itself on
//! reload.
//!
//! A brush and a tool are the same thing to this module, a function called
//! once a frame while the mouse is held (see [`Kind`]). The difference is what
//! the panel does with them: a brush paints the material picked in the panel,
//! in its own way, so a material and a brush are chosen together; a tool does
//! something else with the cursor. Even the plain brush is a script,
//! `disk.js`, so there is one way to paint rather than a built-in way and a
//! plugin way.
//!
//! # Why a script never touches the world itself
//!
//! Materials are data the kernels read, so a script cannot give one an
//! `update` function any more than a Rust material can (see
//! [`crate::materials`]). What it can do is what the built-in materials do:
//! fill in the properties and the reaction rules. A tool is different. It runs
//! on the CPU once a frame, at cursor rate, so a real JavaScript function is
//! fine there, and so is an event, which runs once a tick. Even so, the
//! function is not handed the simulation. `sandy.paint`, `sandy.wind`,
//! `sandy.heat` and the rest queue a [`Command`], and the queue is drained
//! and applied once the script has returned (see
//! [`Plugins::apply_commands`]), so the script engine and the GPU state
//! never have to know about each other.
//!
//! That goes for the one thing a script can ask about the world as well.
//! `sandy.ground` queues the question like any other command, and the answer
//! is handed to the function the script gave with it once the queue is
//! drained. Nothing else is ever read back for a script: the world lives on
//! the GPU, and reading it means waiting for the GPU, which a click can
//! afford and a tick cannot. So what an event does tick after tick it does
//! blind, and the commands are made to suit that: a fill that only goes
//! over the materials it names, and a projectile that the GPU itself stops
//! when it runs into something (see [`crate::sim::Simulation::shoot`]).
//!
//! A world is the same idea at a larger scale. Its `generate` function paints
//! into a [`Canvas`] in main memory, and when it returns the whole grid goes
//! to the GPU in one write (see [`Plugins::generate`]). The canvas is handed
//! to the script as an object, `w`, that only works while that one generation
//! is running.
//!
//! # Sandbox
//!
//! The engine is QuickJS with the standard JavaScript library and nothing
//! else: no file system, no network, no `require` or `import` of anything
//! outside the script, since none of those exist in the engine unless the
//! host adds them. What the host adds is `sandy`, `console` (whose output
//! goes to the log), `print` as another name for `console.log`, and
//! `assert(condition, message)`. `Math.random` is the game's own generator,
//! reseeded from the world seed before each world is built, so a world that
//! scatters things with it is still the same world for the same seed. A
//! plugin is something the user chose to drop on the window, so this is not
//! a security boundary, but a plugin has no business with any of that and a
//! broken one should not be able to do much harm.
//!
//! # How the engine is driven
//!
//! rquickjs only lets the engine be used inside [`Context::with`], and that
//! call cannot be nested: a Rust function a script calls is already inside
//! one. So every operation here comes in two: a public method that opens the
//! context, and a `*_in` method that takes a [`Ctx`] it was given and does
//! the work. The control script in [`crate::scripting`] runs its requests
//! from inside a script call and uses the `*_in` half.

use std::cell::{Ref, RefCell};
use std::fmt;
use std::path::Path;
use std::rc::Rc;

use rquickjs::class::{Trace, Tracer};
use rquickjs::function::{Opt, Rest};
use rquickjs::{
    CaughtError, Class, Coerced, Context, Ctx, Error, Exception, FromJs, Function, JsLifetime,
    Module, Object, Persistent, Runtime, Type, Value,
};

use crate::materials::{EMPTY, Look, MaterialId, MaterialInfo, Registry, Rule};
use crate::sim::{Cut, Grid, Shot, Simulation};
use crate::worldgen::{Canvas, Noise};

/// The widest brush a script can ask for, in cells. The paint and gust kernels
/// are dispatched over the brush's bounding square, so an unbounded radius
/// would be an unbounded amount of GPU work for one call.
const MAX_RADIUS: i32 = 512;

/// The biggest projectile a script can shoot, as the radius of its blob in
/// cells. The blob is moved by a single GPU thread a cell at a time (see
/// [`crate::kernels::fly`]), so it has to stay small.
const MAX_HEAD: i32 = 16;

/// Where the user's own plugins are looked for at startup, relative to the
/// working directory. Every `.js` file in it is loaded, in name order, after
/// the built-in ones.
pub const PLUGIN_DIR: &str = "plugins";

/// The plugins that ship with the game, compiled into the binary so they are
/// there wherever it is run from. They are ordinary scripts in `src/plugins/`
/// and go through the same loader as a dropped file, which also makes them the
/// worked examples of what a plugin can do.
pub const BUILTIN: &[(&str, &str)] = &[
    // The acids come first so that they keep their place in the picker, right
    // after the built-in five, and every rule that names them comes later.
    ("hydrochloric.js", include_str!("plugins/hydrochloric.js")),
    ("sulfuric.js", include_str!("plugins/sulfuric.js")),
    ("disk.js", include_str!("plugins/disk.js")),
    ("fan.js", include_str!("plugins/fan.js")),
    // Steam's rules name fire, so fire has to be registered first.
    ("fire.js", include_str!("plugins/fire.js")),
    ("spray.js", include_str!("plugins/spray.js")),
    ("steam.js", include_str!("plugins/steam.js")),
    // Wood's rules name fire too.
    ("wood.js", include_str!("plugins/wood.js")),
    // Smoke retunes wood's rules, so wood has to be in first.
    ("smoke.js", include_str!("plugins/smoke.js")),
    // Black sand retunes a rule of hydrochloric acid's, so that has to be in
    // first.
    ("blacksand.js", include_str!("plugins/blacksand.js")),
    // Char's rules name wood, leaves, steam and sulfuric acid.
    ("char.js", include_str!("plugins/char.js")),
    // The gas the two acids give off between them.
    (
        "hydrogenchloride.js",
        include_str!("plugins/hydrogenchloride.js"),
    ),
    // Salt's rules name nearly everything above it.
    ("salt.js", include_str!("plugins/salt.js")),
    // Sulfate retunes a rule of salt's, so salt has to be in first.
    ("sulfate.js", include_str!("plugins/sulfate.js")),
    // Ice's rules name salt and salt water.
    ("ice.js", include_str!("plugins/ice.js")),
    ("dryice.js", include_str!("plugins/dryice.js")),
    // Oil's rules name smoke.
    ("oil.js", include_str!("plugins/oil.js")),
    // Sulfur's rules name ice, carbon dioxide and the waters above.
    ("sulfur.js", include_str!("plugins/sulfur.js")),
    // Glass's rules name sodium sulfate.
    ("glass.js", include_str!("plugins/glass.js")),
    // The torch and the frost name nothing: they only heat and cool.
    ("torch.js", include_str!("plugins/torch.js")),
    // The disasters name fire, wood, leaves and salt water, and the panel
    // lists their tools in this order.
    ("meteor.js", include_str!("plugins/meteor.js")),
    ("tsunami.js", include_str!("plugins/tsunami.js")),
    ("gammaray.js", include_str!("plugins/gammaray.js")),
    // The worlds only name materials when they are generated, so they could
    // go anywhere, but the panel lists them in this order.
    ("worlds.js", include_str!("plugins/worlds.js")),
    ("caverns.js", include_str!("plugins/caverns.js")),
];

/// The two kinds of script a stroke can drive. They are registered with
/// `sandy.brush` and `sandy.tool` and kept in separate lists, so the panel can
/// put the brushes next to the materials and the tools on their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Paints the material picked in the panel, in its own way.
    Brush,
    /// Does something else with the cursor.
    Tool,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Brush => "brush",
            Kind::Tool => "tool",
        }
    }
}

/// Something a script asked the world to do, waiting for the app to do it.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// Stamp a disk of a material, as the brush does.
    Paint {
        x: i32,
        y: i32,
        radius: i32,
        material: MaterialId,
    },
    /// Blow a gust, as the wind tool does. The push is in cells per tick.
    Wind {
        x: i32,
        y: i32,
        radius: i32,
        dvx: f32,
        dvy: f32,
    },
    /// Warm or cool a disk, as the torch does. The push is in degrees at the
    /// centre, negative to cool.
    Heat {
        x: i32,
        y: i32,
        radius: i32,
        degrees: f32,
    },
    /// Fill a rectangle, both corners included. With `over`, only the cells
    /// holding one of those materials are filled, and with `cut`, only the
    /// part of the rectangle to one side of a slanting line.
    Fill {
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        material: MaterialId,
        over: Option<Vec<MaterialId>>,
        cut: Option<Cut>,
    },
    /// Fly a projectile along one leg of its flight; see
    /// [`Simulation::shoot`].
    Shoot(Shot),
    /// Find where the ground starts in every column, looking through the
    /// materials in `through`, and hand the answer to the function the
    /// script gave, which is kept under `reply` until then.
    Survey {
        through: Vec<MaterialId>,
        reply: u64,
    },
}

impl Command {
    /// Do it to the world. A survey is the one command this cannot finish,
    /// since its other half is a call back into the script; see
    /// [`Plugins::apply_commands`], which is what everything but a test
    /// should go through.
    fn apply(self, sim: &mut Simulation) {
        match self {
            Command::Fill {
                x0,
                y0,
                x1,
                y1,
                material,
                over,
                cut,
            } => match (over, cut) {
                (None, None) => sim.fill(x0, y0, x1, y1, material),
                (Some(over), cut) => sim.fill_over((x0, y0), (x1, y1), material, &over, cut),
                // A cut with nothing said about what to go over goes over
                // everything, as a plain fill does.
                (None, cut) => {
                    let all: Vec<MaterialId> = (0..=MaterialId::MAX).collect();
                    sim.fill_over((x0, y0), (x1, y1), material, &all, cut);
                }
            },
            Command::Shoot(shot) => sim.shoot(&shot),
            Command::Survey { .. } => {}
            Command::Paint {
                x,
                y,
                radius,
                material,
            } => sim.paint_disk(x, y, radius, material),
            Command::Wind {
                x,
                y,
                radius,
                dvx,
                dvy,
            } => sim.add_wind_disk(x, y, radius, dvx, dvy),
            Command::Heat {
                x,
                y,
                radius,
                degrees,
            } => sim.heat_disk(x, y, radius, degrees),
        }
    }
}

/// One frame of a stroke, as a plugin tool sees it. Positions are grid cells.
#[derive(Clone, Copy, Debug)]
pub struct Stroke {
    pub x: i32,
    pub y: i32,
    /// Where the cursor was on the previous frame of this stroke, or the same
    /// place as `x`/`y` on its first frame, so `x - px` is always a direction.
    pub px: i32,
    pub py: i32,
    /// Whether this is the first frame since the button went down.
    pub first: bool,
    /// The size set in the panel, in cells.
    pub radius: i32,
    /// The material chosen in the panel, which is what a brush paints.
    pub material: MaterialId,
}

/// How much a script registered when it was loaded, for the panel to report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub materials: usize,
    pub rules: usize,
    pub brushes: usize,
    pub tools: usize,
    pub worlds: usize,
    pub events: usize,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = |n: usize, one: &str, many: &str| {
            if n == 1 {
                format!("{n} {one}")
            } else {
                format!("{n} {many}")
            }
        };
        write!(
            f,
            "{}, {}, {}, {}, {}, {}",
            count(self.materials, "material", "materials"),
            count(self.rules, "rule", "rules"),
            count(self.brushes, "brush", "brushes"),
            count(self.tools, "tool", "tools"),
            count(self.worlds, "world", "worlds"),
            count(self.events, "event", "events")
        )
    }
}

/// A JavaScript function kept outside the engine's context, which is how a
/// handle to one survives between calls.
type Callback = Persistent<Function<'static>>;

/// A brush or a tool a script registered.
struct PluginTool {
    name: String,
    on_drag: Callback,
    /// The letter that picks it from the keyboard, in upper case. Only a
    /// tool can have one.
    key: Option<char>,
}

/// An event a script registered: something that goes on by itself, a tick at
/// a time.
struct PluginEvent {
    name: String,
    /// Called before every tick of the world.
    on_tick: Callback,
    /// Called when the world has been cleared or replaced, so whatever the
    /// event had under way can be dropped with the world it was in.
    on_clear: Option<Callback>,
    /// It threw. It has been reported, and it is not called again until it
    /// is registered again, so a mistake in it shows once and not sixty
    /// times a second.
    failed: bool,
}

/// The two things an event is called for.
#[derive(Clone, Copy)]
enum Hook {
    Tick,
    Clear,
}

/// The letters the game has shortcuts of its own on, which a tool cannot ask
/// for. They are the ones `handle_key` in `app.rs` answers to.
pub const TAKEN_KEYS: &str = "CFGHRSVWXZ";

/// How many times over the queue is drained in one go. Answering a
/// `sandy.ground` runs a script, which may queue more, and that is drained
/// too, but a script that asks again from inside every answer would never
/// let the frame end. Whatever is left after this many rounds waits for the
/// next time.
const REPLY_ROUNDS: usize = 4;

/// A world preset a script registered: a name for the panel, the function
/// that paints it, and the temperature its air is at, if it said.
struct PluginWorld {
    name: String,
    generate: Callback,
    ambient: Option<f32>,
}

/// Everything the `sandy` functions write to. The closures behind them each
/// hold a handle to this, and so does [`Plugins`], which is how what a script
/// did gets back out.
struct Shared {
    registry: Registry,
    brushes: Vec<PluginTool>,
    tools: Vec<PluginTool>,
    worlds: Vec<PluginWorld>,
    events: Vec<PluginEvent>,
    commands: Vec<Command>,
    /// The functions waiting for an answer from the world, each under the
    /// number its [`Command::Survey`] carries.
    replies: Vec<(u64, Callback)>,
    /// The number the next of those gets.
    next_reply: u64,
    /// The [`Simulation::epoch`] the events last saw. When the world's has
    /// moved on, it was cleared or replaced, and they are told.
    epoch: u32,
    /// How many ticks the events have been called for, which is what an
    /// event is handed as `tick`.
    tick: u64,
    /// The world being generated, while a world's `generate` function is
    /// running, and nothing the rest of the time. See [`Plugins::generate`].
    canvas: Option<Canvas>,
    /// Which generation is running, counted up each time one starts, so a
    /// handle a script kept from an earlier one can be told apart from the
    /// current one.
    generation: u64,
    /// What the script currently being loaded has registered so far.
    report: Report,
    /// Whether a material or a rule has been added since the host last
    /// uploaded the tables to the GPU. A control script can register either
    /// at any point, not only while a plugin file is loading, so the host
    /// asks before every tick and every frame rather than after every load.
    stale: bool,
    /// What `Math.random` draws from. JavaScript has no way to seed its own,
    /// and a world has to be the same for the same seed.
    rng: fastrand::Rng,
    /// The size of the world a script sees, as `sandy.width` and
    /// `sandy.height`, and the size of the canvas a world is painted on.
    grid: Grid,
}

impl Shared {
    fn list(&self, kind: Kind) -> &[PluginTool] {
        match kind {
            Kind::Brush => &self.brushes,
            Kind::Tool => &self.tools,
        }
    }

    fn list_mut(&mut self, kind: Kind) -> &mut Vec<PluginTool> {
        match kind {
            Kind::Brush => &mut self.brushes,
            Kind::Tool => &mut self.tools,
        }
    }
}

/// `sandy.brush` and `sandy.tool`: the same registration, into different
/// lists. A name already in the list is replaced in place, so its position,
/// which is what the panel's selection refers to, stays put.
fn register<'js>(
    ctx: &Ctx<'js>,
    shared: &Rc<RefCell<Shared>>,
    kind: Kind,
    spec: &Object<'js>,
) -> rquickjs::Result<()> {
    let name: String = required(ctx, spec, "name")?;
    if name.trim().is_empty() {
        return Err(fail(ctx, format!("a {} needs a name", kind.word())));
    }
    let on_drag: Function = required(ctx, spec, "onDrag")?;
    let on_drag = Persistent::save(ctx, on_drag);
    let key: Option<String> = field(ctx, spec, "key")?;
    let mut shared = shared.borrow_mut();
    let key = match key {
        Some(key) => Some(shortcut(ctx, &shared, kind, &name, &key)?),
        None => None,
    };
    let list = shared.list_mut(kind);
    match list
        .iter_mut()
        .find(|entry| entry.name.eq_ignore_ascii_case(&name))
    {
        Some(entry) => {
            entry.on_drag = on_drag;
            entry.key = key;
        }
        None => list.push(PluginTool { name, on_drag, key }),
    }
    match kind {
        Kind::Brush => shared.report.brushes += 1,
        Kind::Tool => shared.report.tools += 1,
    }
    Ok(())
}

/// The `key` a tool asked for, as the letter the app will look it up by. It
/// has to be one letter, and one that nothing else answers to: not the game,
/// and not another tool.
fn shortcut(
    ctx: &Ctx<'_>,
    shared: &Shared,
    kind: Kind,
    name: &str,
    key: &str,
) -> rquickjs::Result<char> {
    if kind != Kind::Tool {
        return Err(fail(ctx, "only a tool can have a 'key'"));
    }
    let mut letters = key.chars();
    let letter = match (letters.next(), letters.next()) {
        (Some(letter), None) if letter.is_ascii_alphabetic() => letter.to_ascii_uppercase(),
        _ => {
            return Err(fail(
                ctx,
                format!("'key' should be one letter, like \"M\", not \"{key}\""),
            ));
        }
    };
    if TAKEN_KEYS.contains(letter) {
        return Err(fail(ctx, format!("the game already uses the {letter} key")));
    }
    if let Some(other) = shared
        .tools
        .iter()
        .find(|entry| entry.key == Some(letter) && !entry.name.eq_ignore_ascii_case(name))
    {
        return Err(fail(
            ctx,
            format!("the {letter} key already picks the {} tool", other.name),
        ));
    }
    Ok(letter)
}

/// `sandy.event`: the same registration once more, for something that runs
/// by itself. A name already in the list is replaced in place, which also
/// gives an event that failed another go.
fn register_event<'js>(
    ctx: &Ctx<'js>,
    shared: &Rc<RefCell<Shared>>,
    spec: &Object<'js>,
) -> rquickjs::Result<()> {
    let name: String = required(ctx, spec, "name")?;
    if name.trim().is_empty() {
        return Err(fail(ctx, "an event needs a name"));
    }
    let on_tick: Function = required(ctx, spec, "onTick")?;
    let on_clear: Option<Function> = field(ctx, spec, "onClear")?;
    let event = PluginEvent {
        name,
        on_tick: Persistent::save(ctx, on_tick),
        on_clear: on_clear.map(|on_clear| Persistent::save(ctx, on_clear)),
        failed: false,
    };
    let mut shared = shared.borrow_mut();
    match shared
        .events
        .iter_mut()
        .find(|entry| entry.name.eq_ignore_ascii_case(&event.name))
    {
        Some(entry) => *entry = event,
        None => shared.events.push(event),
    }
    shared.report.events += 1;
    Ok(())
}

/// `sandy.world`: the same registration again, for a landscape. A name
/// already in the list is replaced in place, so the panel's choice of world
/// still points at the same entry.
fn register_world<'js>(
    ctx: &Ctx<'js>,
    shared: &Rc<RefCell<Shared>>,
    spec: &Object<'js>,
) -> rquickjs::Result<()> {
    let name: String = required(ctx, spec, "name")?;
    if name.trim().is_empty() {
        return Err(fail(ctx, "a world needs a name"));
    }
    let generate: Function = required(ctx, spec, "generate")?;
    let generate = Persistent::save(ctx, generate);
    let ambient: Option<f64> = field(ctx, spec, "ambient")?;
    let ambient = ambient.map(|c| c as f32);
    let mut shared = shared.borrow_mut();
    match shared
        .worlds
        .iter_mut()
        .find(|entry| entry.name.eq_ignore_ascii_case(&name))
    {
        Some(entry) => {
            entry.generate = generate;
            entry.ambient = ambient;
        }
        None => shared.worlds.push(PluginWorld {
            name,
            generate,
            ambient,
        }),
    }
    shared.report.worlds += 1;
    Ok(())
}

/// What a world's `generate` function is handed: the seed and the size of
/// the world, and the methods that paint into the canvas. It is only good
/// for the one generation it was made for; the canvas is taken away when the
/// function returns, and a stashed handle used later says so.
#[derive(JsLifetime)]
#[rquickjs::class]
struct World {
    shared: Rc<RefCell<Shared>>,
    seed: u32,
    /// The generation this handle belongs to; see [`Shared::generation`].
    generation: u64,
}

/// Nothing in a world handle is a JavaScript value, so there is nothing for
/// the garbage collector to follow.
impl<'js> Trace<'js> for World {
    fn trace<'a>(&self, _tracer: Tracer<'a, 'js>) {}
}

impl World {
    /// The canvas, as long as this handle's generation is the one running.
    fn canvas<'a>(
        &self,
        ctx: &Ctx<'_>,
        shared: &'a mut Shared,
    ) -> rquickjs::Result<&'a mut Canvas> {
        if shared.generation != self.generation {
            return Err(fail(ctx, "this world has already been built"));
        }
        shared
            .canvas
            .as_mut()
            .ok_or_else(|| fail(ctx, "this world has already been built"))
    }

    /// Run `f` on the canvas, with a material a script named resolved to its
    /// id first, since both live in the same borrow.
    fn paint(
        &self,
        ctx: &Ctx<'_>,
        material: &Value<'_>,
        f: impl FnOnce(&mut Canvas, MaterialId),
    ) -> rquickjs::Result<()> {
        let shared = &mut *self.shared.borrow_mut();
        let material = resolve(ctx, &shared.registry, material, "material")?;
        let canvas = self.canvas(ctx, shared)?;
        f(canvas, material);
        Ok(())
    }
}

/// A cell coordinate a script gave, which may be a float from its arithmetic.
/// Rounded down, so a tree planted at `top - 0.5` stands on the cell above.
fn cell(v: f64) -> i64 {
    if v.is_finite() {
        v.floor() as i64
    } else {
        // Off the grid, so anything painted here is clipped away.
        i64::MIN / 2
    }
}

#[rquickjs::methods]
impl World {
    #[qjs(get)]
    fn seed(&self) -> u32 {
        self.seed
    }

    #[qjs(get)]
    fn width(&self) -> u32 {
        self.shared.borrow().grid.width
    }

    #[qjs(get)]
    fn height(&self) -> u32 {
        self.shared.borrow().grid.height
    }

    /// Put a material in one cell.
    fn set<'js>(
        &self,
        ctx: Ctx<'js>,
        x: f64,
        y: f64,
        material: Value<'js>,
    ) -> rquickjs::Result<()> {
        self.paint(&ctx, &material, |canvas, m| canvas.set(cell(x), cell(y), m))
    }

    /// The material at a cell, or undefined off the grid.
    fn get(&self, ctx: Ctx<'_>, x: f64, y: f64) -> rquickjs::Result<Option<MaterialId>> {
        let shared = &mut *self.shared.borrow_mut();
        Ok(self.canvas(&ctx, shared)?.get(cell(x), cell(y)))
    }

    /// Fill a rectangle, both corners included.
    fn fill<'js>(
        &self,
        ctx: Ctx<'js>,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        material: Value<'js>,
    ) -> rquickjs::Result<()> {
        self.paint(&ctx, &material, |canvas, m| {
            canvas.fill(cell(x0), cell(y0), cell(x1), cell(y1), m)
        })
    }

    /// Fill a circle, the way the plain brush does.
    fn disk<'js>(
        &self,
        ctx: Ctx<'js>,
        x: f64,
        y: f64,
        radius: f64,
        material: Value<'js>,
    ) -> rquickjs::Result<()> {
        let radius = clamp_radius(radius) as i64;
        self.paint(&ctx, &material, |canvas, m| {
            canvas.disk(cell(x), cell(y), radius, m)
        })
    }
}

/// The JavaScript engine, the materials, brushes and tools the scripts have
/// registered, and the commands they have queued.
pub struct Plugins {
    // Declared before the context so it is dropped first: what it holds are
    // handles into the engine, and the engine has to still be there to give
    // them back.
    shared: Rc<RefCell<Shared>>,
    context: Context,
}

impl Default for Plugins {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Plugins {
    fn drop(&mut self) {
        // The closures behind the `sandy` functions hold the shared state,
        // and the shared state holds functions the engine owns. The engine
        // only goes away once nothing points into it, so the cycle is cut
        // here, from this side.
        let mut shared = self.shared.borrow_mut();
        shared.brushes.clear();
        shared.tools.clear();
        shared.worlds.clear();
        shared.events.clear();
        shared.replies.clear();
    }
}

impl Plugins {
    /// An engine with the `sandy` object in it and the built-in materials in
    /// its registry, and no scripts loaded yet. The world it describes to
    /// scripts is the desktop one until [`Plugins::set_grid`] says otherwise.
    pub fn new() -> Self {
        Self::build().expect("build the JavaScript engine")
    }

    fn build() -> rquickjs::Result<Self> {
        let runtime = Runtime::new()?;
        let context = Context::full(&runtime)?;
        let shared = Rc::new(RefCell::new(Shared {
            registry: Registry::builtin(),
            brushes: Vec::new(),
            tools: Vec::new(),
            worlds: Vec::new(),
            events: Vec::new(),
            commands: Vec::new(),
            replies: Vec::new(),
            next_reply: 0,
            epoch: 0,
            tick: 0,
            canvas: None,
            generation: 0,
            report: Report::default(),
            stale: false,
            rng: fastrand::Rng::with_seed(0),
            grid: Grid::DESKTOP,
        }));
        context.with(|ctx| {
            install_globals(&ctx, Sink::Log)?;
            install_sandy(&ctx, &shared)
        })?;
        Ok(Plugins { shared, context })
    }

    /// The size of the world scripts are told about.
    pub fn grid(&self) -> Grid {
        self.shared.borrow().grid
    }

    /// Tell scripts the world is `grid` cells: what `sandy.width` and
    /// `sandy.height` say, and the size of the canvas a world paints. A
    /// phone's grid is only known once its screen is, so this comes after
    /// [`Plugins::new`] and before any script that might read them.
    pub fn set_grid(&mut self, grid: Grid) {
        self.shared.borrow_mut().grid = grid;
        self.context
            .with(|ctx| -> rquickjs::Result<()> {
                let sandy: Object = ctx.globals().get("sandy")?;
                sandy.set("width", grid.width)?;
                sandy.set("height", grid.height)
            })
            .expect("the sandy object is always there");
    }

    /// Run every script in [`BUILTIN`]. One failing is a bug in the repo rather
    /// than in anything the user did, so it is logged and the rest still load.
    pub fn load_builtin(&mut self) {
        for (name, source) in BUILTIN {
            match self.load(name, source) {
                Ok(report) => log::info!("loaded built-in plugin {name}: {report}"),
                Err(err) => log::error!("built-in plugin {name} failed: {err}"),
            }
        }
    }

    /// Load every `.js` file in [`PLUGIN_DIR`], in name order, and say how
    /// each went: its file name, and the report or the error. No folder is
    /// simply no plugins; a script that fails does not stop the rest loading.
    pub fn load_dir(&mut self) -> Vec<(String, Result<Report, String>)> {
        let Ok(entries) = std::fs::read_dir(PLUGIN_DIR) else {
            return Vec::new();
        };
        let mut paths: Vec<_> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "js"))
            .collect();
        paths.sort();
        paths
            .iter()
            .map(|path| {
                let label = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let result = self.load_file(path);
                match &result {
                    Ok(report) => log::info!("loaded plugin {}: {report}", path.display()),
                    Err(err) => log::error!("plugin {} failed: {err}", path.display()),
                }
                (label, result)
            })
            .collect()
    }

    /// Run the script in `path`. What it registers stays registered even if it
    /// then fails partway through, so a script that got as far as adding a
    /// material has added it.
    pub fn load_file(&mut self, path: &Path) -> Result<Report, String> {
        self.context.with(|ctx| self.load_file_in(&ctx, path))
    }

    /// [`Plugins::load_file`], from inside the engine.
    pub(crate) fn load_file_in(&self, ctx: &Ctx<'_>, path: &Path) -> Result<Report, String> {
        let source =
            std::fs::read_to_string(path).map_err(|err| format!("could not read it: {err}"))?;
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        self.load_in(ctx, &name, &source)
    }

    /// Run `source` as a script. `name` is what the engine puts in front of
    /// the line number in an error message.
    pub fn load(&mut self, name: &str, source: &str) -> Result<Report, String> {
        self.context.with(|ctx| self.load_in(&ctx, name, source))
    }

    /// [`Plugins::load`], from inside the engine.
    pub(crate) fn load_in(
        &self,
        ctx: &Ctx<'_>,
        name: &str,
        source: &str,
    ) -> Result<Report, String> {
        self.shared.borrow_mut().report = Report::default();
        let result = (|| -> rquickjs::Result<()> {
            let module = Module::declare(ctx.clone(), name, source)?;
            let (_, finished) = module.eval()?;
            // A plugin runs to the end as it is loaded. Awaiting something
            // that resolves on its own is fine; awaiting something that
            // never comes is the one way to get here with the promise still
            // pending.
            finished.finish::<()>().map_err(|err| match err {
                Error::WouldBlock => fail(
                    ctx,
                    "the plugin is waiting on something that never comes; a plugin has to finish as it is loaded",
                ),
                other => other,
            })
        })();
        let report = self.shared.borrow().report;
        result.map(|()| report).map_err(|err| describe(ctx, err))
    }

    /// The engine's context, for the control script in [`crate::scripting`],
    /// which runs in it alongside the plugins.
    pub(crate) fn context(&self) -> &Context {
        &self.context
    }

    /// The names of the brushes or tools scripts have registered, in the order
    /// they were added. The panel's choice of brush, and a
    /// [`crate::ui::Tool::Plugin`], are indexes into these.
    pub fn names(&self, kind: Kind) -> Vec<String> {
        self.shared
            .borrow()
            .list(kind)
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// Where the brush or tool called `name`, in any case, sits in
    /// [`Plugins::names`].
    pub fn index_of(&self, kind: Kind, name: &str) -> Option<usize> {
        self.shared
            .borrow()
            .list(kind)
            .iter()
            .position(|entry| entry.name.eq_ignore_ascii_case(name))
    }

    /// Where the world called `name`, in any case, sits in
    /// [`Plugins::world_names`].
    pub fn world_index(&self, name: &str) -> Option<usize> {
        self.shared
            .borrow()
            .worlds
            .iter()
            .position(|entry| entry.name.eq_ignore_ascii_case(name))
    }

    /// Give a brush or a tool one frame of a stroke. Whatever it asks for lands
    /// in the command queue; see [`Plugins::take_commands`].
    pub fn run(&mut self, kind: Kind, index: usize, stroke: Stroke) -> Result<(), String> {
        self.context
            .with(|ctx| self.run_in(&ctx, kind, index, stroke))
    }

    /// [`Plugins::run`], from inside the engine.
    pub(crate) fn run_in(
        &self,
        ctx: &Ctx<'_>,
        kind: Kind,
        index: usize,
        stroke: Stroke,
    ) -> Result<(), String> {
        // The function is cloned out so the borrow is released before the
        // call, since the script will want to borrow the queue itself.
        let on_drag = self
            .shared
            .borrow()
            .list(kind)
            .get(index)
            .map(|entry| entry.on_drag.clone())
            .ok_or_else(|| format!("there is no {} number {index}", kind.word()))?;
        (|| -> rquickjs::Result<()> {
            let on_drag = on_drag.restore(ctx)?;
            let t = Object::new(ctx.clone())?;
            t.set("x", stroke.x)?;
            t.set("y", stroke.y)?;
            t.set("px", stroke.px)?;
            t.set("py", stroke.py)?;
            t.set("first", stroke.first)?;
            t.set("radius", stroke.radius)?;
            t.set("material", stroke.material)?;
            on_drag.call::<_, ()>((t,))
        })()
        .map_err(|err| describe(ctx, err))
    }

    /// The names of the worlds scripts have registered, in the order they were
    /// added. The panel's choice of world is an index into these.
    pub fn world_names(&self) -> Vec<String> {
        self.shared
            .borrow()
            .worlds
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// The ambient temperature world number `index` asked for, in degrees
    /// Celsius, or `None` if it did not say, or there is no such world.
    pub fn world_ambient(&self, index: usize) -> Option<f32> {
        self.shared
            .borrow()
            .worlds
            .get(index)
            .and_then(|entry| entry.ambient)
    }

    /// Build world number `index` from `seed`: run its `generate` function
    /// over a fresh canvas and hand back the grid it painted, one material
    /// per cell from the top left, for [`crate::sim::Simulation::load`].
    ///
    /// The same world and seed always give the same grid. `Math.random` is
    /// reseeded from `seed` first, so a script can scatter trees with it
    /// and still be reproducible; the noise it makes carries its own seed.
    pub fn generate(&mut self, index: usize, seed: u32) -> Result<Vec<MaterialId>, String> {
        self.context.with(|ctx| self.generate_in(&ctx, index, seed))
    }

    /// [`Plugins::generate`], from inside the engine.
    pub(crate) fn generate_in(
        &self,
        ctx: &Ctx<'_>,
        index: usize,
        seed: u32,
    ) -> Result<Vec<MaterialId>, String> {
        let generate = self
            .shared
            .borrow()
            .worlds
            .get(index)
            .map(|entry| entry.generate.clone())
            .ok_or_else(|| format!("there is no world number {index}"))?;
        let generation = {
            let mut shared = self.shared.borrow_mut();
            let grid = shared.grid;
            shared.canvas = Some(Canvas::new(grid.width, grid.height));
            shared.generation += 1;
            shared.rng.seed(u64::from(seed));
            shared.generation
        };

        let result = (|| -> rquickjs::Result<()> {
            let generate = generate.restore(ctx)?;
            let world = Class::instance(
                ctx.clone(),
                World {
                    shared: self.shared.clone(),
                    seed,
                    generation,
                },
            )?;
            generate.call::<_, ()>((world,))
        })();
        // The canvas comes out whatever happened, so a script that failed
        // halfway leaves nothing behind for the next one to paint over.
        let canvas = self.shared.borrow_mut().canvas.take();
        result.map_err(|err| describe(ctx, err))?;
        Ok(canvas.expect("the canvas is only taken here").into_cells())
    }

    /// Every material and rule, built in and from scripts.
    pub fn registry(&self) -> Ref<'_, Registry> {
        Ref::map(self.shared.borrow(), |shared| &shared.registry)
    }

    /// Whether a material or a rule has been added since this was last
    /// called, which is the host's cue to upload the tables again.
    pub fn take_stale(&mut self) -> bool {
        std::mem::take(&mut self.shared.borrow_mut().stale)
    }

    /// Everything scripts have asked the world to do since this was last
    /// called, in order, taken off the queue without being done: how a test
    /// looks at what a script asked for. [`Plugins::apply_commands`] is what
    /// does it.
    #[cfg(test)]
    fn take_commands(&mut self) -> Vec<Command> {
        std::mem::take(&mut self.shared.borrow_mut().commands)
    }

    /// Do everything scripts have asked the world to do since this was last
    /// called, in order. A `sandy.ground` is answered here, by calling the
    /// function the script gave with it, and whatever that asks for is done
    /// as well. The error, if there is one, is the first of those functions
    /// to fail; the rest of the queue is still done.
    pub fn apply_commands(&mut self, sim: &mut Simulation) -> Result<(), String> {
        self.context.with(|ctx| self.apply_commands_in(&ctx, sim))
    }

    /// [`Plugins::apply_commands`], from inside the engine.
    pub(crate) fn apply_commands_in(
        &self,
        ctx: &Ctx<'_>,
        sim: &mut Simulation,
    ) -> Result<(), String> {
        let mut first = None;
        for _ in 0..REPLY_ROUNDS {
            let commands = std::mem::take(&mut self.shared.borrow_mut().commands);
            if commands.is_empty() {
                break;
            }
            for command in commands {
                let Command::Survey { through, reply } = command else {
                    command.apply(sim);
                    continue;
                };
                // The function comes off the list before it is called, so
                // the borrow is over and it is called once whatever happens.
                let callback = {
                    let mut shared = self.shared.borrow_mut();
                    shared
                        .replies
                        .iter()
                        .position(|(id, _)| *id == reply)
                        .map(|index| shared.replies.swap_remove(index).1)
                };
                let Some(callback) = callback else {
                    continue;
                };
                let answered = sim.read_ground(&through).and_then(|ground| {
                    callback
                        .restore(ctx)
                        .and_then(|callback| callback.call::<_, ()>((ground,)))
                        .map_err(|err| describe(ctx, err))
                });
                if let Err(err) = answered {
                    first.get_or_insert(err);
                }
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// The letter that picks each tool from the keyboard, for the ones that
    /// asked for one, in the order of [`Plugins::names`].
    pub fn tool_keys(&self) -> Vec<Option<char>> {
        self.shared
            .borrow()
            .tools
            .iter()
            .map(|entry| entry.key)
            .collect()
    }

    /// Which tool the letter `key` picks, in either case, if any does.
    pub fn tool_for_key(&self, key: char) -> Option<usize> {
        let key = key.to_ascii_uppercase();
        self.shared
            .borrow()
            .tools
            .iter()
            .position(|entry| entry.key == Some(key))
    }

    /// The names of the events scripts have registered, in the order they
    /// were added.
    #[cfg(test)]
    fn event_names(&self) -> Vec<String> {
        self.shared
            .borrow()
            .events
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// Tell the events if the world has been cleared or replaced since they
    /// were last told, so that what they had under way goes with it. A tick
    /// does this itself. It is also worth doing before a tool is used, so
    /// that a tool used on a fresh world while it is paused does not have
    /// what it started thrown out when the world runs again.
    pub fn notice(&mut self, sim: &Simulation) -> Result<(), String> {
        self.context.with(|ctx| self.notice_in(&ctx, sim))
    }

    /// [`Plugins::notice`], from inside the engine.
    pub(crate) fn notice_in(&self, ctx: &Ctx<'_>, sim: &Simulation) -> Result<(), String> {
        let epoch = sim.epoch();
        let before = std::mem::replace(&mut self.shared.borrow_mut().epoch, epoch);
        if before == epoch {
            return Ok(());
        }
        self.call_events(ctx, Hook::Clear)
    }

    /// One tick of the world, with the events run first: this is how the
    /// world is stepped whenever there are plugins about, in place of
    /// [`Simulation::step`]. Each event's `onTick` is called, what they and
    /// anything before them queued is done, and then the world moves.
    ///
    /// The world moves whatever the scripts did. An event that throws is
    /// switched off until it is registered again, and the error that comes
    /// back is the first one of this tick, for the panel.
    pub fn step(&mut self, sim: &mut Simulation) -> Result<(), String> {
        self.context.with(|ctx| self.step_in(&ctx, sim))
    }

    /// [`Plugins::step`], from inside the engine.
    pub(crate) fn step_in(&self, ctx: &Ctx<'_>, sim: &mut Simulation) -> Result<(), String> {
        let cleared = self.notice_in(ctx, sim);
        let ticked = self.call_events(ctx, Hook::Tick);
        self.shared.borrow_mut().tick += 1;
        let applied = self.apply_commands_in(ctx, sim);
        sim.step();
        cleared.and(ticked).and(applied)
    }

    /// Call every event that has not failed, for a tick or for a cleared
    /// world. One that throws is marked as failed, and the first error is
    /// what comes back, once the rest have had their turn.
    fn call_events(&self, ctx: &Ctx<'_>, hook: Hook) -> Result<(), String> {
        // The functions are cloned out so the borrow is released before any
        // is called, as for a tool.
        let (tick, calls) = {
            let shared = self.shared.borrow();
            let calls: Vec<(usize, Callback)> = shared
                .events
                .iter()
                .enumerate()
                .filter(|(_, event)| !event.failed)
                .filter_map(|(index, event)| {
                    let callback = match hook {
                        Hook::Tick => Some(event.on_tick.clone()),
                        Hook::Clear => event.on_clear.clone(),
                    };
                    callback.map(|callback| (index, callback))
                })
                .collect();
            (shared.tick, calls)
        };
        let mut first = None;
        for (index, callback) in calls {
            let result = (|| -> rquickjs::Result<()> {
                let callback = callback.restore(ctx)?;
                match hook {
                    Hook::Tick => {
                        let e = Object::new(ctx.clone())?;
                        e.set("tick", tick as f64)?;
                        callback.call::<_, ()>((e,))
                    }
                    Hook::Clear => callback.call::<_, ()>(()),
                }
            })();
            if let Err(err) = result {
                let err = describe(ctx, err);
                let mut shared = self.shared.borrow_mut();
                // Events are only ever added or replaced in place, so the
                // index still points at the one that was called.
                let event = &mut shared.events[index];
                event.failed = true;
                first.get_or_insert(format!("the {} event failed: {err}", event.name));
            }
        }
        first.map_or(Ok(()), Err)
    }
}

/// Put the `sandy` object in the globals, with every function on it holding
/// a handle to `shared`.
fn install_sandy<'js>(ctx: &Ctx<'js>, shared: &Rc<RefCell<Shared>>) -> rquickjs::Result<()> {
    let sandy = Object::new(ctx.clone())?;
    let grid = shared.borrow().grid;
    sandy.set("width", grid.width)?;
    sandy.set("height", grid.height)?;

    let s = shared.clone();
    sandy.set(
        "material",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, spec: Object<'js>| -> rquickjs::Result<MaterialId> {
                let info = material_from(&ctx, &spec)?;
                let mut shared = s.borrow_mut();
                let id = shared
                    .registry
                    .add_material(info)
                    .map_err(|message| fail(&ctx, message))?;
                shared.report.materials += 1;
                shared.stale = true;
                Ok(id)
            },
        )?,
    )?;

    let s = shared.clone();
    sandy.set(
        "rule",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, spec: Object<'js>| -> rquickjs::Result<()> {
                let shared = &mut *s.borrow_mut();
                let actor = resolve(&ctx, &shared.registry, &spec.get("actor")?, "actor")?;
                let product = resolve(&ctx, &shared.registry, &spec.get("product")?, "product")?;
                let look = look_from(&ctx, optional(&ctx, &spec, "look", None)?)?;
                let chance: u32 = optional(&ctx, &spec, "chance", 1)?;
                if chance == 0 {
                    return Err(fail(
                        &ctx,
                        "chance is one in how many ticks, so it cannot be 0",
                    ));
                }
                let above = degrees(&ctx, &spec, "above")?;
                let below = degrees(&ctx, &spec, "below")?;
                if let (Some(above), Some(below)) = (above, below)
                    && above >= below
                {
                    return Err(fail(
                        &ctx,
                        format!("a rule above {above} and below {below} can never fire"),
                    ));
                }
                // A rule can be set off by a neighbour, by a temperature, or
                // by both. One with neither would fire on nothing at all.
                let trigger: Value<'js> = spec.get("trigger")?;
                let trigger = if trigger.type_of().is_void() {
                    if above.is_none() && below.is_none() {
                        return Err(fail(
                            &ctx,
                            "a rule needs a 'trigger', or a temperature it fires 'above' or 'below'",
                        ));
                    }
                    None
                } else {
                    Some(resolve(&ctx, &shared.registry, &trigger, "trigger")?)
                };
                shared.registry.add_rule(Rule {
                    actor,
                    trigger,
                    product,
                    look,
                    chance,
                    above,
                    below,
                });
                shared.report.rules += 1;
                shared.stale = true;
                Ok(())
            },
        )?,
    )?;

    for (key, kind) in [("brush", Kind::Brush), ("tool", Kind::Tool)] {
        let s = shared.clone();
        sandy.set(
            key,
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, spec: Object<'js>| {
                register(&ctx, &s, kind, &spec)
            })?,
        )?;
    }

    let s = shared.clone();
    sandy.set(
        "world",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, spec: Object<'js>| {
            register_world(&ctx, &s, &spec)
        })?,
    )?;

    let s = shared.clone();
    sandy.set(
        "event",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, spec: Object<'js>| {
            register_event(&ctx, &s, &spec)
        })?,
    )?;

    sandy.set(
        "noise",
        Function::new(
            ctx.clone(),
            |ctx: Ctx<'js>, spec: Object<'js>| -> rquickjs::Result<Class<'js, Noise>> {
                let noise = Noise::from_spec(&ctx, &spec)?;
                Class::instance(ctx, noise)
            },
        )?,
    )?;

    let s = shared.clone();
    sandy.set(
        "find",
        Function::new(ctx.clone(), move |name: String| -> Option<MaterialId> {
            s.borrow().registry.find(&name)
        })?,
    )?;

    let s = shared.clone();
    sandy.set(
        "paint",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, x: f64, y: f64, radius: f64, material: Value<'js>| {
                let mut shared = s.borrow_mut();
                let material = resolve(&ctx, &shared.registry, &material, "material")?;
                shared.commands.push(Command::Paint {
                    x: x.round() as i32,
                    y: y.round() as i32,
                    radius: clamp_radius(radius),
                    material,
                });
                Ok::<(), Error>(())
            },
        )?,
    )?;

    let s = shared.clone();
    sandy.set(
        "wind",
        Function::new(
            ctx.clone(),
            move |x: f64, y: f64, radius: f64, dvx: f64, dvy: f64| {
                s.borrow_mut().commands.push(Command::Wind {
                    x: x.round() as i32,
                    y: y.round() as i32,
                    radius: clamp_radius(radius),
                    dvx: dvx as f32,
                    dvy: dvy as f32,
                });
            },
        )?,
    )?;

    let s = shared.clone();
    sandy.set(
        "heat",
        Function::new(
            ctx.clone(),
            move |x: f64, y: f64, radius: f64, degrees: f64| {
                s.borrow_mut().commands.push(Command::Heat {
                    x: x.round() as i32,
                    y: y.round() as i32,
                    radius: clamp_radius(radius),
                    degrees: degrees as f32,
                });
            },
        )?,
    )?;

    // A rectangle, corners rounded down as a world's own `fill` rounds
    // them. The last argument is optional and narrows it: a list of
    // materials is the ones to go over, and an object can say that as
    // `over` and cut the rectangle along a line as well; see `fill_options`.
    let s = shared.clone();
    sandy.set(
        "fill",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>,
                  x0: f64,
                  y0: f64,
                  x1: f64,
                  y1: f64,
                  material: Value<'js>,
                  options: Opt<Value<'js>>| {
                let mut shared = s.borrow_mut();
                let material = resolve(&ctx, &shared.registry, &material, "material")?;
                let (over, cut) = match options.0.filter(|options| !options.type_of().is_void()) {
                    Some(options) => fill_options(&ctx, &shared.registry, options)?,
                    None => (None, None),
                };
                shared.commands.push(Command::Fill {
                    x0: near(cell(x0)),
                    y0: near(cell(y0)),
                    x1: near(cell(x1)),
                    y1: near(cell(y1)),
                    material,
                    over,
                    cut,
                });
                Ok::<(), Error>(())
            },
        )?,
    )?;

    // Where the ground is. The answer cannot be given on the spot, since
    // the script is never handed the world, so it goes to a function, which
    // is called once the queue is drained: `sandy.ground(spec, reply)`, or
    // just `sandy.ground(reply)`.
    let s = shared.clone();
    sandy.set(
        "ground",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, first: Value<'js>, second: Opt<Value<'js>>| {
                let (spec, reply) = match second.0 {
                    Some(second) => (first.into_object(), second),
                    None => (None, first),
                };
                let Some(reply) = reply.into_function() else {
                    return Err(fail(
                        &ctx,
                        "sandy.ground needs a function to hand the ground to",
                    ));
                };
                let mut shared = s.borrow_mut();
                let through = match spec {
                    Some(spec) => match field::<Value>(&ctx, &spec, "through")? {
                        Some(through) => materials(&ctx, &shared.registry, through, "through")?,
                        None => Vec::new(),
                    },
                    None => Vec::new(),
                };
                let id = shared.next_reply;
                shared.next_reply += 1;
                shared.replies.push((id, Persistent::save(&ctx, reply)));
                shared.commands.push(Command::Survey { through, reply: id });
                Ok::<(), Error>(())
            },
        )?,
    )?;

    let s = shared.clone();
    sandy.set(
        "shoot",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, spec: Object<'js>| {
            let mut shared = s.borrow_mut();
            let shot = shot_from(&ctx, &shared.registry, &spec)?;
            shared.commands.push(Command::Shoot(shot));
            Ok::<(), Error>(())
        })?,
    )?;

    ctx.globals().set("sandy", sandy)?;

    // `Math.random` is replaced with the game's own generator, which is what
    // lets a world be reseeded (see `Plugins::generate`).
    let s = shared.clone();
    let math: Object = ctx.globals().get("Math")?;
    math.set(
        "random",
        Function::new(ctx.clone(), move || -> f64 { s.borrow_mut().rng.f64() })?,
    )?;
    Ok(())
}

/// Where `console` writes.
#[derive(Clone, Copy)]
pub(crate) enum Sink {
    /// The log, which is where a plugin's output belongs: nobody is watching
    /// stdout while the window is up.
    Log,
    /// Standard output, for a control script run from a terminal, whose
    /// output is the point.
    Stdout,
}

/// Put `console`, `print` and `assert` in the globals. QuickJS has none of
/// them of its own; `console` is a host's to provide.
pub(crate) fn install_globals<'js>(ctx: &Ctx<'js>, sink: Sink) -> rquickjs::Result<()> {
    let console = Object::new(ctx.clone())?;
    for (name, level) in [
        ("log", log::Level::Info),
        ("info", log::Level::Info),
        ("debug", log::Level::Debug),
        ("warn", log::Level::Warn),
        ("error", log::Level::Error),
    ] {
        let function = Function::new(ctx.clone(), move |ctx: Ctx<'js>, args: Rest<Value<'js>>| {
            let text = args
                .0
                .iter()
                .map(|value| show(&ctx, value))
                .collect::<Vec<_>>()
                .join(" ");
            match sink {
                Sink::Log => log::log!(target: "plugin", level, "{text}"),
                // Warnings and errors go to stderr, as they do in a
                // browser or Node. `log::Level` counts errors lowest.
                Sink::Stdout if level <= log::Level::Warn => eprintln!("{text}"),
                Sink::Stdout => {
                    use std::io::Write as _;
                    let mut out = std::io::stdout().lock();
                    let _ = writeln!(out, "{text}");
                    let _ = out.flush();
                }
            }
        })?;
        if name == "log" {
            ctx.globals().set("print", function.clone())?;
        }
        console.set(name, function)?;
    }
    ctx.globals().set("console", console)?;

    ctx.globals().set(
        "assert",
        Function::new(
            ctx.clone(),
            |ctx: Ctx<'js>, condition: Coerced<bool>, message: Opt<Value<'js>>| {
                if condition.0 {
                    Ok(())
                } else {
                    let message = message
                        .0
                        .map(|value| show(&ctx, &value))
                        .unwrap_or_else(|| "assertion failed".to_string());
                    Err(fail(&ctx, message))
                }
            },
        )?,
    )?;
    Ok(())
}

/// A value as `console.log` shows it: a string as it is, an object as JSON,
/// and anything else the way JavaScript would turn it into a string.
fn show<'js>(ctx: &Ctx<'js>, value: &Value<'js>) -> String {
    if let Some(string) = value.as_string() {
        return string.to_string().unwrap_or_default();
    }
    if value.is_object()
        && !value.is_function()
        && !value.is_error()
        && let Ok(Some(json)) = ctx.json_stringify(value.clone())
        && let Ok(text) = json.to_string()
    {
        return text;
    }
    Coerced::<String>::from_js(ctx, value.clone())
        .map(|text| text.0)
        .unwrap_or_else(|_| value.type_name().to_string())
}

/// An error for the script, raised where it made the call.
pub(crate) fn fail(ctx: &Ctx<'_>, message: impl fmt::Display) -> Error {
    Exception::throw_message(ctx, &message.to_string())
}

/// A field of a spec object, or nothing if it is missing, null or undefined.
/// A field of the wrong type is an error naming the field.
pub(crate) fn field<'js, T: FromJs<'js>>(
    ctx: &Ctx<'js>,
    spec: &Object<'js>,
    key: &str,
) -> rquickjs::Result<Option<T>> {
    let value: Value<'js> = spec.get(key)?;
    if value.type_of().is_void() {
        return Ok(None);
    }
    let found = value.type_name();
    T::from_js(ctx, value).map(Some).map_err(|err| match err {
        Error::Exception => Error::Exception,
        Error::FromJs { to, message, .. } => {
            let mut text = format!("'{key}' should be {}, not a {found}", kind_of(to));
            if let Some(message) = message.filter(|message| !message.is_empty()) {
                text.push_str(&format!(" ({message})"));
            }
            fail(ctx, text)
        }
        other => fail(ctx, format!("'{key}': {other}")),
    })
}

/// The Rust type a conversion wanted, said the way a script would put it.
fn kind_of(to: &str) -> &str {
    match to {
        "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "i64" | "u64" | "f32" | "f64" | "usize"
        | "isize" | "int" | "float" | "number" => "a number",
        "bool" => "a boolean",
        _ if to.eq_ignore_ascii_case("string") => "a string",
        _ if to.eq_ignore_ascii_case("function") => "a function",
        _ if to.eq_ignore_ascii_case("array") || to.starts_with("Vec") => "an array",
        _ if to.eq_ignore_ascii_case("object") => "an object",
        other => other,
    }
}

/// A field that has to be there.
fn required<'js, T: FromJs<'js>>(
    ctx: &Ctx<'js>,
    spec: &Object<'js>,
    key: &str,
) -> rquickjs::Result<T> {
    field(ctx, spec, key)?.ok_or_else(|| fail(ctx, format!("'{key}' is required")))
}

/// A field that may be missing, in which case `default` stands in.
pub(crate) fn optional<'js, T: FromJs<'js>>(
    ctx: &Ctx<'js>,
    spec: &Object<'js>,
    key: &str,
    default: T,
) -> rquickjs::Result<T> {
    Ok(field(ctx, spec, key)?.unwrap_or(default))
}

fn material_from<'js>(ctx: &Ctx<'js>, spec: &Object<'js>) -> rquickjs::Result<MaterialInfo> {
    let name: String = required(ctx, spec, "name")?;
    if name.trim().is_empty() {
        return Err(fail(ctx, "a material needs a name"));
    }
    let color: Vec<f64> = required(ctx, spec, "color")?;
    let channel = |v: f64| (v.is_finite() && (0.0..=255.0).contains(&v)).then_some(v as u8);
    let [Some(r), Some(g), Some(b)] = color.iter().map(|&v| channel(v)).collect::<Vec<_>>()[..]
    else {
        return Err(fail(
            ctx,
            "'color' should be three numbers from 0 to 255, like [200, 120, 40]",
        ));
    };
    Ok(MaterialInfo {
        // Material names are `&'static str` because the built-in ones are
        // constants. A script's material lives as long as the game does too,
        // so its name is simply never freed. Reloading a script leaks the few
        // bytes of the old name, which is nothing.
        name: name.leak(),
        color: [r, g, b],
        jitter: optional(ctx, spec, "jitter", 0)?,
        density: required(ctx, spec, "density")?,
        mobile: optional(ctx, spec, "mobile", false)?,
        passable: optional(ctx, spec, "passable", true)?,
        liquid: optional(ctx, spec, "liquid", false)?,
        spread: optional(ctx, spec, "spread", 0)?,
        windborne: optional(ctx, spec, "windborne", false)?,
        glow: optional(ctx, spec, "glow", false)?,
        draft: optional(ctx, spec, "draft", 0)?,
        tint: optional(ctx, spec, "tint", false)?,
        hidden: optional(ctx, spec, "hidden", false)?,
        temperature: degrees(ctx, spec, "temperature")?,
        hold: optional(ctx, spec, "hold", 0)?,
        conduct: optional(ctx, spec, "conduct", 64)?,
    })
}

/// A temperature in degrees Celsius, which may be missing. Whole degrees are
/// all a cell can hold, so a fraction is rounded, and anything a cell could
/// not hold is refused.
fn degrees<'js>(ctx: &Ctx<'js>, spec: &Object<'js>, key: &str) -> rquickjs::Result<Option<i16>> {
    let Some(value) = field::<f64>(ctx, spec, key)? else {
        return Ok(None);
    };
    let coldest = -273.0;
    let hottest = f64::from(crate::kernels::celsius(crate::kernels::TEMP_MAX - 1));
    if !value.is_finite() || !(coldest..=hottest).contains(&value) {
        return Err(fail(
            ctx,
            format!("'{key}' should be a temperature from {coldest} to {hottest} degrees"),
        ));
    }
    Ok(Some(value.round() as i16))
}

/// A material named by a script: its id, or its name in any case.
pub(crate) fn resolve(
    ctx: &Ctx<'_>,
    registry: &Registry,
    value: &Value<'_>,
    what: &str,
) -> rquickjs::Result<MaterialId> {
    let by_id = |id: f64| {
        if id.fract() == 0.0 && (0.0..registry.materials().len() as f64).contains(&id) {
            Ok(id as MaterialId)
        } else {
            Err(fail(
                ctx,
                format!("{what}: there is no material with id {id}"),
            ))
        }
    };
    match value.type_of() {
        Type::Int | Type::Float => by_id(value.as_number().unwrap_or(f64::NAN)),
        Type::String => {
            let name = value.as_string().expect("a string value").to_string()?;
            registry
                .find(&name)
                .ok_or_else(|| fail(ctx, format!("{what}: there is no material called '{name}'")))
        }
        Type::Undefined | Type::Null | Type::Uninitialized => {
            Err(fail(ctx, format!("'{what}' is required")))
        }
        other => Err(fail(
            ctx,
            format!("{what} should be a material name or id, not a {other}"),
        )),
    }
}

/// A list of materials a script gave, each by name or by id.
fn materials<'js>(
    ctx: &Ctx<'js>,
    registry: &Registry,
    value: Value<'js>,
    what: &str,
) -> rquickjs::Result<Vec<MaterialId>> {
    let Some(list) = value.into_array() else {
        return Err(fail(
            ctx,
            format!("'{what}' should be a list of materials, like [\"Empty\", \"Water\"]"),
        ));
    };
    list.iter::<Value>()
        .map(|entry| resolve(ctx, registry, &entry?, what))
        .collect()
}

/// What `sandy.fill` was given after the material, as the materials to go
/// over and the line to cut along. A list is the materials. An object may
/// have that list as `over`, and a line as `below` or `above`: two places,
/// `[[x, y], [x, y]]`, with only the part of the rectangle on or under the
/// line through them filled, or only the part on or over it.
fn fill_options<'js>(
    ctx: &Ctx<'js>,
    registry: &Registry,
    options: Value<'js>,
) -> rquickjs::Result<(Option<Vec<MaterialId>>, Option<Cut>)> {
    if options.is_array() {
        return Ok((Some(materials(ctx, registry, options, "over")?), None));
    }
    let Some(spec) = options.as_object() else {
        return Err(fail(
            ctx,
            "what comes after the material should be a list of materials to fill over, \
             or an object with 'over', 'below' or 'above'",
        ));
    };
    let over = match field::<Value>(ctx, spec, "over")? {
        Some(over) => Some(materials(ctx, registry, over, "over")?),
        None => None,
    };
    let below = line(ctx, spec, "below", true)?;
    let above = line(ctx, spec, "above", false)?;
    if below.is_some() && above.is_some() {
        return Err(fail(
            ctx,
            "a fill is cut 'below' a line or 'above' it, not both",
        ));
    }
    Ok((over, below.or(above)))
}

/// A line a spec may give as two places, `[[x, y], [x, y]]`, as a cut that
/// keeps the side `below` says. It has to lean one way or the other, or lie
/// flat: an upright line has no above or below.
fn line<'js>(
    ctx: &Ctx<'js>,
    spec: &Object<'js>,
    key: &str,
    below: bool,
) -> rquickjs::Result<Option<Cut>> {
    let Some(ends) = field::<Vec<Vec<f64>>>(ctx, spec, key)? else {
        return Ok(None);
    };
    let place = |end: &Vec<f64>| match end[..] {
        [x, y] => Some((near(cell(x + 0.5)), near(cell(y + 0.5)))),
        _ => None,
    };
    let (from, to) = match &ends[..] {
        [from, to] => (place(from), place(to)),
        _ => (None, None),
    };
    let (Some(from), Some(to)) = (from, to) else {
        return Err(fail(
            ctx,
            format!("'{key}' should be a line through two places, like [[0, 10], [50, 40]]"),
        ));
    };
    if from.0 == to.0 {
        return Err(fail(
            ctx,
            format!("'{key}' cannot be an upright line: its two places are in the same column"),
        ));
    }
    Ok(Some(Cut { from, to, below }))
}

/// A cell coordinate brought within reach of the grid, so that arithmetic on
/// it in a kernel cannot overflow whatever a script passed. Anything this
/// moves was far off the grid and still is.
fn near(v: i64) -> i32 {
    const FAR: i64 = 1 << 20;
    v.clamp(-FAR, FAR) as i32
}

/// A place a script gave as `[x, y]`, to the nearest cell.
fn point<'js>(ctx: &Ctx<'js>, spec: &Object<'js>, key: &str) -> rquickjs::Result<(i32, i32)> {
    let pair: Vec<f64> = required(ctx, spec, key)?;
    match pair[..] {
        [x, y] => Ok((near(cell(x + 0.5)), near(cell(y + 0.5)))),
        _ => Err(fail(
            ctx,
            format!("'{key}' should be a place, like [10, 20]"),
        )),
    }
}

/// A material a spec may name, or `default` if it does not.
fn material_or<'js>(
    ctx: &Ctx<'js>,
    registry: &Registry,
    spec: &Object<'js>,
    key: &str,
    default: MaterialId,
) -> rquickjs::Result<MaterialId> {
    let value: Value<'js> = spec.get(key)?;
    if value.type_of().is_void() {
        Ok(default)
    } else {
        resolve(ctx, registry, &value, key)
    }
}

/// The spec `sandy.shoot` is given, as the [`Shot`] it asks for. Only the two
/// ends of the leg and what the projectile is made of have to be there. Left
/// out, the projectile is a single cell, leaves nothing behind, and stops
/// where it hits without a blast.
fn shot_from<'js>(
    ctx: &Ctx<'js>,
    registry: &Registry,
    spec: &Object<'js>,
) -> rquickjs::Result<Shot> {
    let radius: f64 = optional(ctx, spec, "radius", 0.0)?;
    let blast: f64 = optional(ctx, spec, "blast", 0.0)?;
    let blast = clamp_radius(blast);
    // The heart of the blast is only there if the script said what it is
    // made of, and is half the blast across unless it said how big as well.
    let core: Value<'js> = spec.get("core")?;
    let (core, core_radius) = if core.type_of().is_void() {
        (EMPTY, -1)
    } else {
        let core = resolve(ctx, registry, &core, "core")?;
        let size: f64 = optional(ctx, spec, "coreRadius", f64::from(blast) / 2.0)?;
        (core, clamp_radius(size).min(blast))
    };
    let push: f64 = optional(ctx, spec, "push", 0.0)?;
    Ok(Shot {
        from: point(ctx, spec, "from")?,
        to: point(ctx, spec, "to")?,
        head: resolve(ctx, registry, &spec.get("head")?, "head")?,
        radius: clamp_radius(radius).min(MAX_HEAD),
        trail: material_or(ctx, registry, spec, "trail", EMPTY)?,
        blast,
        core,
        core_radius,
        shell: material_or(ctx, registry, spec, "shell", EMPTY)?,
        push: if push.is_finite() { push as f32 } else { 0.0 },
    })
}

fn look_from(ctx: &Ctx<'_>, name: Option<String>) -> rquickjs::Result<Look> {
    match name.as_deref().map(str::to_ascii_lowercase).as_deref() {
        None | Some("ortho") => Ok(Look::Ortho),
        Some("around") => Ok(Look::Around),
        Some("above") => Ok(Look::Above),
        Some("below") => Ok(Look::Below),
        Some(other) => Err(fail(
            ctx,
            format!("look should be ortho, around, above or below, not '{other}'"),
        )),
    }
}

pub(crate) fn clamp_radius(radius: f64) -> i32 {
    if radius.is_finite() {
        (radius.round() as i32).clamp(0, MAX_RADIUS)
    } else {
        0
    }
}

/// The one line of an error worth showing on the panel: what went wrong, and
/// where in the script if that can be told. The engine keeps a stack with
/// every error it throws, with the file and line of each frame, and the
/// topmost frame that is in a script rather than in the host is the line
/// worth pointing at. This takes the error out of the engine, so it has to
/// be called from where the error was made.
pub(crate) fn describe(ctx: &Ctx<'_>, err: Error) -> String {
    match CaughtError::from_error(ctx, err) {
        CaughtError::Exception(exception) => {
            let name = exception
                .get::<_, Option<Coerced<String>>>("name")
                .ok()
                .flatten()
                .map(|name| name.0)
                .unwrap_or_default();
            let message = exception.message().unwrap_or_default();
            let mut text = match (name.as_str(), message.as_str()) {
                ("" | "Error", message) => message.to_string(),
                (name, "") => name.to_string(),
                (name, message) => format!("{name}: {message}"),
            };
            if text.is_empty() {
                text = "an error with no message".to_string();
            }
            if let Some(place) = exception.stack().as_deref().and_then(place) {
                text = format!("{text} (at {place})");
            }
            text
        }
        // `throw "a string"` is legal, and all there is to say is the string.
        CaughtError::Value(value) => show(ctx, &value),
        CaughtError::Error(err) => err.to_string(),
    }
}

/// The first frame of a stack that names a place in a script, as
/// `file:line:column`. The engine writes a frame as `at name (file:line:col)`
/// or, for a syntax error, `at file:line:col`, and a frame in the host as
/// `at name (native)`, which is skipped.
fn place(stack: &str) -> Option<String> {
    stack.lines().find_map(|line| {
        let line = line.trim().strip_prefix("at ")?;
        let inner = match line.rsplit_once(" (") {
            Some((_, rest)) => rest.strip_suffix(')').unwrap_or(rest),
            None => line,
        };
        let (head, last) = inner.rsplit_once(':')?;
        last.parse::<u32>().ok()?;
        (!head.is_empty()).then(|| inner.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::{EMPTY, LAVA, SAND, SOIL, STONE, WATER};
    use crate::sim::{GRID_H, GRID_W};

    #[test]
    fn scripts_are_told_the_size_of_the_world_and_paint_to_it() {
        // Until told otherwise a script sees the desktop grid. A phone tells
        // the plugins its own grid before they load, and from then on that is
        // what `sandy.width` says and the size of the canvas a world paints.
        let mut plugins = Plugins::new();
        assert_eq!(plugins.grid(), Grid::DESKTOP);
        plugins
            .load(
                "size.js",
                "assert(sandy.width === 3000 && sandy.height === 1500);",
            )
            .unwrap();

        let phone = Grid {
            width: 520,
            height: 1156,
        };
        plugins.set_grid(phone);
        assert_eq!(plugins.grid(), phone);
        plugins
            .load(
                "flat.js",
                r#"
                assert(sandy.width === 520 && sandy.height === 1156);
                sandy.world({ name: "Flat", generate: (w) => {
                    assert(w.width === 520 && w.height === 1156);
                    w.fill(0, w.height - 1, w.width - 1, w.height - 1, "Stone");
                } });
                "#,
            )
            .unwrap();
        let cells = plugins.generate(0, 1).unwrap();
        assert_eq!(cells.len(), phone.cells());
        assert_eq!(cells.iter().filter(|&&m| m == STONE).count(), 520);
    }

    #[test]
    fn a_script_can_add_a_material_and_a_rule() {
        let mut plugins = Plugins::new();
        let report = plugins
            .load(
                "acid.js",
                r#"
                const acid = sandy.material({
                    name: "Acid", color: [1, 2, 3], density: 120,
                    mobile: true, liquid: true, spread: 200, glow: true,
                });
                sandy.rule({ actor: "stone", trigger: acid, product: "Empty",
                             look: "around", chance: 6 });
                "#,
            )
            .unwrap();
        assert_eq!(
            report,
            Report {
                materials: 1,
                rules: 1,
                brushes: 0,
                tools: 0,
                worlds: 0,
                events: 0,
            }
        );
        assert_eq!(
            report.to_string(),
            "1 material, 1 rule, 0 brushes, 0 tools, 0 worlds, 0 events"
        );

        let registry = plugins.registry();
        let acid = registry.find("Acid").expect("the material was registered");
        assert_eq!(acid as usize, registry.materials().len() - 1);
        let info = &registry.materials()[acid as usize];
        assert_eq!(info.name, "Acid");
        assert_eq!(info.color, [1, 2, 3]);
        assert_eq!(info.density, 120);
        assert!(info.mobile && info.liquid && info.glow);
        assert!(info.passable, "passable defaults to true");
        assert!(!info.windborne, "windborne defaults to false");
        assert_eq!(info.jitter, 0);
        assert_eq!(info.draft, 0, "draft defaults to zero");
        assert!(info.pickable(), "hidden defaults to false");
        assert_eq!(info.temperature, None, "no temperature of its own");
        assert_eq!(info.hold, 0, "and nothing to hold to");
        assert_eq!(info.conduct, 64, "conducts middlingly");

        let rule = registry
            .rules()
            .iter()
            .find(|rule| rule.actor == STONE && rule.trigger == Some(acid))
            .expect("the rule was registered");
        assert_eq!(rule.product, EMPTY);
        assert_eq!(rule.look, Look::Around);
        assert_eq!(rule.chance, 6);
    }

    #[test]
    fn a_rule_can_fire_on_temperature_with_or_without_a_trigger() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "heat.js",
                r#"
                sandy.material({ name: "Ice", color: [1, 2, 3], density: 255,
                                 temperature: -10, hold: 0, conduct: 200 });
                sandy.rule({ actor: "Ice", above: 0, product: "Water", chance: 2 });
                sandy.rule({ actor: "Water", below: 0.4, product: "Ice", chance: 30 });
                sandy.rule({ actor: "Stone", trigger: "Lava", above: 700, product: "Sand" });
                "#,
            )
            .unwrap();
        {
            let registry = plugins.registry();
            let ice = registry.find("Ice").unwrap();
            let info = &registry.materials()[ice as usize];
            assert_eq!(info.temperature, Some(-10));
            assert_eq!(info.conduct, 200);

            let rule = |actor: MaterialId| {
                registry
                    .rules()
                    .iter()
                    .find(|rule| rule.actor == actor)
                    .expect("the rule was registered")
            };
            let melt = rule(ice);
            assert_eq!(melt.trigger, None, "no neighbour needed");
            assert_eq!((melt.above, melt.below), (Some(0), None));
            assert_eq!(melt.product, WATER);
            let freeze = registry
                .rules()
                .iter()
                .find(|rule| rule.actor == WATER && rule.trigger.is_none())
                .unwrap();
            assert_eq!(freeze.below, Some(0), "rounded to a whole degree");
            let warm_touch = rule(STONE);
            assert_eq!(
                warm_touch.trigger,
                Some(LAVA),
                "a trigger and a range together"
            );
            assert_eq!(warm_touch.above, Some(700));
        }

        // A rule with nothing to set it off is refused, and so is a range
        // that nothing could be in.
        let err = plugins
            .load(
                "bad.js",
                r#"sandy.rule({ actor: "Sand", product: "Stone" });"#,
            )
            .unwrap_err();
        assert!(err.contains("trigger"), "{err}");
        let err = plugins
            .load(
                "worse.js",
                r#"sandy.rule({ actor: "Sand", above: 50, below: 20, product: "Stone" });"#,
            )
            .unwrap_err();
        assert!(err.contains("never fire"), "{err}");
        let err = plugins
            .load(
                "cold.js",
                r#"sandy.material({ name: "Void", color: [0, 0, 0], density: 1, temperature: -300 });"#,
            )
            .unwrap_err();
        assert!(err.contains("temperature"), "{err}");
    }

    #[test]
    fn a_world_can_say_how_warm_its_air_is() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "worlds.js",
                r#"
                sandy.world({ name: "Hot", ambient: 35, generate: (w) => {} });
                sandy.world({ name: "Mild", generate: (w) => {} });
                "#,
            )
            .unwrap();
        let hot = plugins.world_index("Hot").unwrap();
        let mild = plugins.world_index("Mild").unwrap();
        assert_eq!(plugins.world_ambient(hot), Some(35.0));
        assert_eq!(plugins.world_ambient(mild), None);
        assert_eq!(plugins.world_ambient(99), None);
    }

    #[test]
    fn loading_a_script_again_replaces_rather_than_duplicates() {
        let mut plugins = Plugins::new();
        // A `const` at the top level, which would be a redeclaration if the
        // second load ran in the same scope as the first.
        let script = |color: &str| {
            r#"const ash = sandy.material({ name: "Ash", color: COLOR, density: 100, mobile: true });
               sandy.tool({ name: "Puff", onDrag: (t) => {} });"#
                .replace("COLOR", color)
        };
        plugins.load("ash.js", &script("[9, 9, 9]")).unwrap();
        let count = plugins.registry().materials().len();
        let id = plugins.registry().find("Ash").unwrap();

        plugins.load("ash.js", &script("[4, 4, 4]")).unwrap();
        let registry = plugins.registry();
        assert_eq!(registry.materials().len(), count);
        assert_eq!(registry.find("Ash"), Some(id));
        assert_eq!(registry.materials()[id as usize].color, [4, 4, 4]);
        assert_eq!(plugins.names(Kind::Tool), ["Puff"]);
    }

    #[test]
    fn a_tool_queues_commands_for_the_app_to_run() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "fan.js",
                r#"
                sandy.tool({ name: "Fan", onDrag: (t) => {
                    sandy.wind(t.x, t.y, t.radius * 3, 0, -4);
                    if (t.first) sandy.paint(t.x, t.y, 2.4, t.material);
                    if (t.x !== t.px) sandy.paint(t.px, t.py, 0, "water");
                } });
                "#,
            )
            .unwrap();
        assert_eq!(plugins.names(Kind::Tool), ["Fan"]);
        assert!(plugins.names(Kind::Brush).is_empty());
        assert!(plugins.take_commands().is_empty());

        let stroke = Stroke {
            x: 10,
            y: 20,
            px: 10,
            py: 20,
            first: true,
            radius: 5,
            material: SAND,
        };
        plugins.run(Kind::Tool, 0, stroke).unwrap();
        assert_eq!(
            plugins.take_commands(),
            [
                Command::Wind {
                    x: 10,
                    y: 20,
                    radius: 15,
                    dvx: 0.0,
                    dvy: -4.0
                },
                Command::Paint {
                    x: 10,
                    y: 20,
                    radius: 2,
                    material: SAND
                },
            ]
        );

        plugins
            .run(
                Kind::Tool,
                0,
                Stroke {
                    x: 12,
                    px: 10,
                    first: false,
                    ..stroke
                },
            )
            .unwrap();
        assert_eq!(
            plugins.take_commands(),
            [
                Command::Wind {
                    x: 12,
                    y: 20,
                    radius: 15,
                    dvx: 0.0,
                    dvy: -4.0
                },
                Command::Paint {
                    x: 10,
                    y: 20,
                    radius: 0,
                    material: WATER
                },
            ]
        );
        assert!(
            plugins.take_commands().is_empty(),
            "taking the queue empties it"
        );
    }

    #[test]
    fn a_fill_a_shot_and_a_survey_are_queued_as_they_were_asked_for() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "asks.js",
                r#"
                sandy.fill(10.9, 20.2, 30, 40, "Water");
                sandy.fill(0, 0, 5, 5, "Sand", ["Empty", "water"]);
                sandy.fill(0, 0, 50, 50, "Stone", { over: ["Empty"], below: [[0, 10], [50, 40]] });
                sandy.fill(0, 0, 50, 50, "Empty", { above: [[50, 40.4], [0, 9.6]] });
                sandy.shoot({ from: [5, 0], to: [8.6, 4.4], head: "Stone" });
                sandy.shoot({ from: [5, 0], to: [8, 4], head: "Stone", radius: 400,
                              trail: "Sand", blast: 20, core: "Lava", shell: "Water", push: 3 });
                sandy.shoot({ from: [5, 0], to: [8, 4], head: "Stone",
                              blast: 20, core: "Lava", coreRadius: 99 });
                sandy.ground({ through: ["Soil"] }, (ground) => {});
                sandy.ground((ground) => {});
                "#,
            )
            .unwrap();
        let shot = Shot {
            from: (5, 0),
            to: (9, 4),
            head: STONE,
            radius: 0,
            trail: EMPTY,
            blast: 0,
            core: EMPTY,
            core_radius: -1,
            shell: EMPTY,
            push: 0.0,
        };
        assert_eq!(
            plugins.take_commands(),
            [
                // Corners are rounded down, as a world's own fill does.
                Command::Fill {
                    x0: 10,
                    y0: 20,
                    x1: 30,
                    y1: 40,
                    material: WATER,
                    over: None,
                    cut: None,
                },
                Command::Fill {
                    x0: 0,
                    y0: 0,
                    x1: 5,
                    y1: 5,
                    material: SAND,
                    over: Some(vec![EMPTY, WATER]),
                    cut: None,
                },
                Command::Fill {
                    x0: 0,
                    y0: 0,
                    x1: 50,
                    y1: 50,
                    material: STONE,
                    over: Some(vec![EMPTY]),
                    cut: Some(Cut {
                        from: (0, 10),
                        to: (50, 40),
                        below: true,
                    }),
                },
                // The ends of a line go to the nearest cell.
                Command::Fill {
                    x0: 0,
                    y0: 0,
                    x1: 50,
                    y1: 50,
                    material: EMPTY,
                    over: None,
                    cut: Some(Cut {
                        from: (50, 40),
                        to: (0, 10),
                        below: false,
                    }),
                },
                // Nothing but the ends and the head: a single cell that
                // stops where it hits.
                Command::Shoot(shot),
                // The head is kept small, and the heart of the blast is
                // half of it unless the script says.
                Command::Shoot(Shot {
                    to: (8, 4),
                    radius: MAX_HEAD,
                    trail: SAND,
                    blast: 20,
                    core: LAVA,
                    core_radius: 10,
                    shell: WATER,
                    push: 3.0,
                    ..shot
                }),
                // And never bigger than the blast.
                Command::Shoot(Shot {
                    to: (8, 4),
                    blast: 20,
                    core: LAVA,
                    core_radius: 20,
                    ..shot
                }),
                Command::Survey {
                    through: vec![SOIL],
                    reply: 0,
                },
                Command::Survey {
                    through: vec![],
                    reply: 1,
                },
            ]
        );

        // What is wrong with a call is said in the script's terms.
        for (source, expected) in [
            (
                r#"sandy.fill(0, 0, 1, 1, "Water", "Empty")"#,
                "list of materials to fill over",
            ),
            (
                r#"sandy.fill(0, 0, 1, 1, "Water", ["Mud"])"#,
                "no material called 'Mud'",
            ),
            (
                r#"sandy.fill(0, 0, 9, 9, "Water", { below: [[3, 0], [3, 9]] })"#,
                "upright line",
            ),
            (
                r#"sandy.fill(0, 0, 9, 9, "Water", { below: [[0, 0]] })"#,
                "a line through two places",
            ),
            (
                r#"sandy.fill(0, 0, 9, 9, "Water",
                              { below: [[0, 0], [9, 9]], above: [[0, 0], [9, 9]] })"#,
                "not both",
            ),
            (
                r#"sandy.shoot({ from: [0, 0], to: [1], head: "Stone" })"#,
                "'to' should be a place",
            ),
            (
                r#"sandy.shoot({ from: [0, 0], to: [1, 1] })"#,
                "'head' is required",
            ),
            (r#"sandy.ground({ through: ["Soil"] })"#, "needs a function"),
        ] {
            let err = plugins.load("wrong.js", source).unwrap_err();
            assert!(err.contains(expected), "{source}: {err}");
        }
        assert!(plugins.take_commands().is_empty());
    }

    #[test]
    fn a_tool_can_ask_for_a_key_that_nothing_else_has() {
        let mut plugins = Plugins::new();
        let report = plugins
            .load(
                "keys.js",
                r#"
                sandy.tool({ name: "Plain", onDrag: (t) => {} });
                sandy.tool({ name: "Meteor", key: "m", onDrag: (t) => {} });
                sandy.event({ name: "Meteor", onTick: (e) => {} });
                "#,
            )
            .unwrap();
        assert_eq!((report.tools, report.events), (2, 1));
        assert_eq!(plugins.event_names(), ["Meteor"]);
        assert_eq!(plugins.tool_keys(), [None, Some('M')]);
        assert_eq!(plugins.tool_for_key('M'), Some(1));
        assert_eq!(plugins.tool_for_key('m'), Some(1), "in either case");
        assert_eq!(plugins.tool_for_key('Q'), None);

        // Loading it again is the same tool keeping its key, not a clash
        // with itself, and it can change key or give it up.
        plugins
            .load(
                "keys.js",
                r#"sandy.tool({ name: "meteor", key: "M", onDrag: (t) => {} });"#,
            )
            .unwrap();
        assert_eq!(plugins.tool_keys(), [None, Some('M')]);
        plugins
            .load(
                "keys.js",
                r#"sandy.tool({ name: "Meteor", onDrag: (t) => {} });"#,
            )
            .unwrap();
        assert_eq!(plugins.tool_keys(), [None, None]);
        plugins
            .load(
                "keys.js",
                r#"sandy.tool({ name: "Meteor", key: "M", onDrag: (t) => {} });"#,
            )
            .unwrap();

        for (source, expected) in [
            (
                r#"sandy.tool({ name: "Other", key: "M", onDrag: (t) => {} })"#,
                "the M key already picks the Meteor tool",
            ),
            (
                r#"sandy.tool({ name: "Other", key: "w", onDrag: (t) => {} })"#,
                "the game already uses the W key",
            ),
            (
                r#"sandy.tool({ name: "Other", key: "MM", onDrag: (t) => {} })"#,
                "'key' should be one letter",
            ),
            (
                r#"sandy.tool({ name: "Other", key: "7", onDrag: (t) => {} })"#,
                "'key' should be one letter",
            ),
            (
                r#"sandy.brush({ name: "Other", key: "B", onDrag: (t) => {} })"#,
                "only a tool can have a 'key'",
            ),
            (r#"sandy.event({ name: "Other" })"#, "'onTick' is required"),
            (
                r#"sandy.event({ name: " ", onTick: () => {} })"#,
                "an event needs a name",
            ),
        ] {
            let err = plugins.load("wrong.js", source).unwrap_err();
            assert!(err.contains(expected), "{source}: {err}");
        }
        // None of those left anything behind.
        assert_eq!(plugins.names(Kind::Tool), ["Plain", "Meteor"]);
        assert_eq!(plugins.event_names(), ["Meteor"]);

        // Every letter the game answers to is refused.
        for letter in TAKEN_KEYS.chars() {
            let source =
                format!(r#"sandy.tool({{ name: "Other", key: "{letter}", onDrag: (t) => {{}} }})"#);
            assert!(plugins.load("wrong.js", &source).is_err(), "{letter}");
        }
    }

    #[test]
    fn a_broken_script_reports_what_went_wrong_and_the_engine_carries_on() {
        let mut plugins = Plugins::new();

        let err = plugins.load("bad.js", "sandy.material({").unwrap_err();
        assert!(err.contains("bad.js"), "a syntax error says where: {err}");

        let err = plugins
            .load(
                "bad.js",
                r#"sandy.material({ name: "Ash", color: [1, 2, 3] })"#,
            )
            .unwrap_err();
        assert!(err.contains("'density' is required"), "{err}");
        assert!(
            err.contains("bad.js:1"),
            "an error from the host says where: {err}"
        );

        let err = plugins
            .load(
                "bad.js",
                r#"sandy.rule({ actor: "Sand", trigger: "Unobtainium", product: 0 })"#,
            )
            .unwrap_err();
        assert!(err.contains("Unobtainium"), "{err}");

        let err = plugins
            .load(
                "bad.js",
                r#"sandy.rule({ actor: "Sand", trigger: "Water", product: 0, look: "sideways" })"#,
            )
            .unwrap_err();
        assert!(err.contains("sideways"), "{err}");

        let err = plugins
            .load(
                "bad.js",
                r#"sandy.material({ name: "Ash", color: [1, 2], density: 5 })"#,
            )
            .unwrap_err();
        assert!(err.contains("color"), "{err}");

        let err = plugins
            .load(
                "bad.js",
                r#"sandy.material({ name: "Ash", color: [1, 2, 3], density: "lots" })"#,
            )
            .unwrap_err();
        assert!(err.contains("'density' should be a number"), "{err}");

        let err = plugins
            .load("bad.js", "throw new Error('no thanks')")
            .unwrap_err();
        assert!(err.contains("no thanks"), "{err}");
        assert!(err.contains("bad.js:1"), "{err}");

        let err = plugins
            .load("bad.js", "\nassert(1 === 2, 'not so')")
            .unwrap_err();
        assert!(err.contains("not so") && err.contains("bad.js:2"), "{err}");

        let err = plugins
            .load("bad.js", "await new Promise(() => {})")
            .unwrap_err();
        assert!(err.contains("never comes"), "{err}");

        plugins
            .load(
                "tool.js",
                "sandy.tool({ name: 'Oops', onDrag: (t) => t.nothing.here })",
            )
            .unwrap();
        let stroke = Stroke {
            x: 0,
            y: 0,
            px: 0,
            py: 0,
            first: true,
            radius: 1,
            material: SAND,
        };
        let err = plugins.run(Kind::Tool, 0, stroke).unwrap_err();
        assert!(err.contains("tool.js:1"), "{err}");
        assert!(plugins.run(Kind::Tool, 1, stroke).is_err(), "no such tool");
        assert!(
            plugins.run(Kind::Brush, 0, stroke).is_err(),
            "no brushes at all"
        );

        // None of that has hurt the engine or the registry.
        let registry_size = plugins.registry().materials().len();
        assert_eq!(plugins.registry().find("Ash"), None);
        plugins
            .load(
                "good.js",
                r#"sandy.material({ name: "Ash", color: [1, 2, 3], density: 5 })"#,
            )
            .unwrap();
        assert_eq!(plugins.registry().materials().len(), registry_size + 1);
    }

    #[test]
    fn the_built_in_plugins_load_cleanly() {
        let mut plugins = Plugins::new();
        for (name, source) in BUILTIN {
            plugins
                .load(name, source)
                .unwrap_or_else(|err| panic!("{name}: {err}"));
        }
        let registry = plugins.registry();
        for name in ["Hydrochloric Acid", "Sulfuric Acid"] {
            let acid = registry.find(name).expect("each acid has a plugin");
            assert!(registry.materials()[acid as usize].liquid);
            assert!(
                registry
                    .rules()
                    .iter()
                    .any(|rule| rule.trigger == Some(acid)),
                "{name} should have rules that fire next to it"
            );
        }
        // The acids keep the place the one acid had, right after the
        // built-in five, so the number keys still reach them.
        assert_eq!(registry.find("Hydrochloric Acid"), Some(6));
        assert_eq!(registry.find("Sulfuric Acid"), Some(7));
        assert!(registry.find("Char").is_some(), "char.js adds Char");
        let soaked = registry.find("Soaked Char").expect("and the soaked kind");
        assert!(
            !registry.materials()[soaked as usize].pickable(),
            "soaked char is an in-between state, kept out of the picker"
        );
        for name in ["Salt", "Salt Water"] {
            assert!(registry.find(name).is_some(), "salt.js adds {name}");
        }
        for name in ["Sodium Sulfate", "Sulfate Water", "Glauber's Salt"] {
            assert!(registry.find(name).is_some(), "sulfate.js adds {name}");
        }
        let tip = registry
            .find("Glauber's Salt Tip")
            .expect("and a needle's tip");
        assert!(
            !registry.materials()[tip as usize].pickable(),
            "which only grows out of the crystal"
        );
        let flame = registry.find("Sodium Flame").expect("and the yellow flame");
        assert!(
            !registry.materials()[flame as usize].pickable(),
            "which only comes from salt in a fire"
        );
        let picked = [
            ("ice.js", "Ice"),
            ("ice.js", "Snow"),
            ("dryice.js", "Dry Ice"),
            ("dryice.js", "Carbon Dioxide"),
            ("oil.js", "Oil"),
            ("sulfur.js", "Sulfur"),
            ("sulfur.js", "Molten Sulfur"),
            ("sulfur.js", "Sulfur Dioxide"),
            ("sulfur.js", "Sulfurous Acid"),
            ("glass.js", "Molten Glass"),
            ("glass.js", "Glass"),
        ];
        for (file, name) in picked {
            let id = registry
                .find(name)
                .unwrap_or_else(|| panic!("{file} adds {name}"));
            assert!(registry.materials()[id as usize].pickable());
        }
        // The in-between states only other materials make.
        for name in [
            "Thawing Ice",
            "Wet Snow",
            "Cold Salt Water",
            "Warm Oil",
            "Burning Oil",
            "Burning Sulfur",
            "Sulfur Flame",
        ] {
            let id = registry.find(name).unwrap_or_else(|| panic!("{name}"));
            assert!(
                !registry.materials()[id as usize].pickable(),
                "{name} should be kept out of the picker"
            );
        }
        let gas = registry
            .find("Hydrogen Chloride")
            .expect("hydrogenchloride.js adds the gas");
        let air = registry.materials()[0].density;
        assert!(
            registry.materials()[gas as usize].density > air,
            "the gas is heavier than air, so it sinks"
        );
        // What the disasters are made of is summoned, never painted.
        for name in ["Meteor", "Surge"] {
            let id = registry.find(name).unwrap_or_else(|| panic!("{name}"));
            assert!(
                !registry.materials()[id as usize].pickable(),
                "{name} should be kept out of the picker"
            );
        }
        drop(registry);
        assert_eq!(plugins.names(Kind::Brush), ["Disk", "Spray"]);
        assert_eq!(
            plugins.names(Kind::Tool),
            ["Fan", "Torch", "Frost", "Meteor", "Tsunami", "Gamma Ray"]
        );
        // The disasters keep the letters they had in Sandy 2, and each has
        // an event to run it once it has been set off.
        assert_eq!(
            plugins.tool_keys(),
            [None, None, None, Some('M'), Some('T'), Some('Y')]
        );
        assert_eq!(plugins.event_names(), ["Meteor", "Tsunami", "Gamma Ray"]);
        assert_eq!(
            plugins.world_names(),
            ["Forest", "Plains", "Ocean", "Desert", "Caverns"]
        );

        // The plain brush is brush zero, the panel's default, and it paints
        // the chosen material at the chosen size, which is all it does.
        let stroke = Stroke {
            x: 40,
            y: 50,
            px: 40,
            py: 50,
            first: true,
            radius: 8,
            material: WATER,
        };
        plugins.run(Kind::Brush, 0, stroke).unwrap();
        assert_eq!(
            plugins.take_commands(),
            [Command::Paint {
                x: 40,
                y: 50,
                radius: 8,
                material: WATER
            }]
        );

        // The spray puts down a scatter of single cells, all within the brush.
        plugins.run(Kind::Brush, 1, stroke).unwrap();
        let commands = plugins.take_commands();
        assert!(commands.len() > 1);
        for command in commands {
            let Command::Paint {
                x,
                y,
                radius,
                material,
            } = command
            else {
                panic!("the spray only paints, but queued {command:?}");
            };
            assert_eq!((radius, material), (0, WATER));
            assert!(
                (x - 40).pow(2) + (y - 50).pow(2) <= 9 * 9,
                "({x}, {y}) is outside the brush"
            );
        }
    }

    #[test]
    fn the_disasters_are_cut_to_the_size_of_the_world() {
        // On a phone's grid, which is a sixth as wide as the desktop's and
        // nearly as tall, the same scripts launch a smaller meteor and a
        // narrower beam. Nothing here needs a world: what the tools and
        // their events ask for is read off the queue.
        let mut plugins = Plugins::new();
        plugins.set_grid(Grid {
            width: 520,
            height: 1156,
        });
        for (name, source) in BUILTIN {
            plugins
                .load(name, source)
                .unwrap_or_else(|err| panic!("{name}: {err}"));
        }
        let meteor = plugins.registry().find("Meteor").unwrap();
        let fire = plugins.registry().find("Fire").unwrap();
        let tool = |plugins: &Plugins, name: &str| plugins.index_of(Kind::Tool, name).unwrap();
        let click = |x, y| Stroke {
            x,
            y,
            px: x,
            py: y,
            first: true,
            radius: 5,
            material: SAND,
        };
        let tick = |plugins: &Plugins| {
            plugins
                .context
                .with(|ctx| plugins.call_events(&ctx, Hook::Tick))
                .unwrap();
        };

        // A meteor aimed low on the left comes in from the right, as far
        // over as there is room for, and is a blob one cell in radius.
        let index = tool(&plugins, "Meteor");
        plugins.run(Kind::Tool, index, click(100, 800)).unwrap();
        assert_eq!(
            plugins.take_commands(),
            [Command::Paint {
                x: 519,
                y: 0,
                radius: 1,
                material: meteor
            }]
        );
        // Held down, it launches no more.
        let held = Stroke {
            first: false,
            ..click(100, 800)
        };
        plugins.run(Kind::Tool, index, held).unwrap();
        assert!(plugins.take_commands().is_empty());

        tick(&plugins);
        let commands = plugins.take_commands();
        let [Command::Shoot(shot)] = commands[..] else {
            panic!("one leg of one flight, but queued {commands:?}");
        };
        assert_eq!(shot.from, (519, 0));
        assert!(shot.to.0 < 519 && shot.to.1 > 0, "down and to the left");
        assert_eq!((shot.head, shot.radius, shot.trail), (meteor, 1, fire));
        assert_eq!((shot.blast, shot.core, shot.core_radius), (20, LAVA, 9));
        assert_eq!(shot.shell, fire);

        // The world being cleared calls the flight off.
        plugins
            .context
            .with(|ctx| plugins.call_events(&ctx, Hook::Clear))
            .unwrap();
        tick(&plugins);
        assert!(plugins.take_commands().is_empty());

        // The beam is seven cells either side of its column here, and its
        // first tick clears from the top of the world down.
        let index = tool(&plugins, "Gamma Ray");
        plugins.run(Kind::Tool, index, click(300, 700)).unwrap();
        assert!(plugins.take_commands().is_empty(), "nothing until it ticks");
        tick(&plugins);
        let commands = plugins.take_commands();
        assert_eq!(
            commands[0],
            Command::Fill {
                x0: 293,
                y0: 0,
                x1: 307,
                y1: 82,
                material: EMPTY,
                over: None,
                cut: None,
            }
        );
        assert!(
            commands[1..].iter().all(|command| matches!(
                command,
                Command::Fill { material, x0, x1, .. }
                    if *material == fire && *x0 >= 293 && *x1 <= 307
            )),
            "the rest is the fire it leaves: {commands:?}"
        );

        // The wave asks where the ground is before it does anything.
        let index = tool(&plugins, "Tsunami");
        plugins.run(Kind::Tool, index, click(100, 600)).unwrap();
        assert!(matches!(
            plugins.take_commands()[..],
            [Command::Survey { .. }]
        ));
    }

    /// How many cells of each material a generated world holds.
    fn census(cells: &[MaterialId]) -> impl Fn(MaterialId) -> usize + '_ {
        move |material| cells.iter().filter(|&&m| m == material).count()
    }

    #[test]
    fn a_script_can_register_a_world_and_paint_it() {
        let mut plugins = Plugins::new();
        let report = plugins
            .load(
                "flat.js",
                r#"
                sandy.world({ name: "Flat", generate: (w) => {
                    assert(w.width === sandy.width && w.height === sandy.height);
                    assert(w.get(0, 0) === 0, "a fresh canvas is air");
                    assert(w.get(-1, 0) === undefined, "off the grid is undefined");
                    // A floor, a pond in it, a boulder, and one grain of sand
                    // off the edge that goes nowhere.
                    w.fill(0, w.height - 10, w.width - 1, w.height - 1, "Stone");
                    w.fill(100, w.height - 10, 199, w.height - 6, "water");
                    w.disk(500, 100, 3, sandy.find("Soil"));
                    w.set(w.width, 5, "Sand");
                    assert(w.get(500, 100) === sandy.find("Soil"));
                } });
                "#,
            )
            .unwrap();
        assert_eq!(report.worlds, 1);
        assert_eq!(plugins.world_names(), ["Flat"]);

        let cells = plugins.generate(0, 5).unwrap();
        assert_eq!(cells.len(), (GRID_W * GRID_H) as usize);
        let count = census(&cells);
        assert_eq!(count(WATER), 100 * 5);
        assert_eq!(count(STONE), (GRID_W * 10) as usize - 100 * 5);
        assert_eq!(count(SAND), 0, "off the grid is clipped");
        assert_eq!(count(SOIL), 29, "a disk of radius three");
        assert_eq!(cells[(100 * GRID_W + 500) as usize], SOIL);

        // Registering the same name again replaces the world in place.
        plugins
            .load(
                "flat.js",
                r#"sandy.world({ name: "flat", generate: (w) => {} })"#,
            )
            .unwrap();
        assert_eq!(plugins.world_names(), ["Flat"]);
        assert!(plugins.generate(0, 5).unwrap().iter().all(|&m| m == EMPTY));
        assert!(plugins.generate(1, 5).is_err(), "no such world");
    }

    #[test]
    fn the_same_seed_builds_the_same_world_and_another_seed_a_different_one() {
        let mut plugins = Plugins::new();
        plugins.load_builtin();
        let forest = plugins
            .world_names()
            .iter()
            .position(|name| name == "Forest")
            .unwrap();
        let first = plugins.generate(forest, 1337).unwrap();
        let again = plugins.generate(forest, 1337).unwrap();
        let other = plugins.generate(forest, 1338).unwrap();
        assert_eq!(first, again, "the seed decides everything, trees included");
        assert_ne!(first, other);

        // The forest has ground, water in the valleys, and trees.
        let count = census(&first);
        let registry = plugins.registry();
        let wood = registry.find("Wood").unwrap();
        let leaves = registry.find("Leaves").unwrap();
        assert!(count(SOIL) > 5_000);
        assert!(count(STONE) > 50_000);
        assert!(count(WATER) > 3_000, "only {} water", count(WATER));
        assert!(count(wood) > 100, "only {} wood", count(wood));
        assert!(
            count(leaves) > count(wood),
            "canopies are bigger than trunks"
        );
        assert!(count(EMPTY) > 100_000, "there is sky");
        // The top row is sky and the bottom row is rock, whatever the seed.
        assert!(first[..GRID_W as usize].iter().all(|&m| m == EMPTY));
        assert!(
            first[((GRID_H - 1) * GRID_W) as usize..]
                .iter()
                .all(|&m| m == STONE)
        );
    }

    #[test]
    fn the_forest_hills_have_gentle_slopes() {
        let mut plugins = Plugins::new();
        plugins.load_builtin();
        let forest = plugins
            .world_names()
            .iter()
            .position(|name| name == "Forest")
            .unwrap();
        for seed in [1, 7, 42, 99, 1337] {
            let cells = plugins.generate(forest, seed).unwrap();
            // The first row of soil or stone in each column.
            let ground: Vec<u32> = (0..GRID_W)
                .map(|x| {
                    (0..GRID_H)
                        .find(|&y| {
                            let m = cells[(y * GRID_W + x) as usize];
                            m == SOIL || m == STONE
                        })
                        .unwrap()
                })
                .collect();
            let steepest = ground
                .windows(2)
                .map(|pair| pair[0].abs_diff(pair[1]))
                .max()
                .unwrap();
            assert!(
                steepest <= 3,
                "seed {seed} has a step of {steepest} cells between columns"
            );
        }
    }

    #[test]
    fn every_built_in_world_builds_and_is_its_own_kind_of_place() {
        let mut plugins = Plugins::new();
        plugins.load_builtin();
        let names = plugins.world_names();
        let by_name = |name: &str| names.iter().position(|n| n == name).unwrap();
        let build =
            |plugins: &mut Plugins, name: &str| plugins.generate(by_name(name), 99).unwrap();

        let plains = build(&mut plugins, "Plains");
        assert_eq!(census(&plains)(WATER), 0, "the plains are dry");
        assert!(census(&plains)(SOIL) > 5_000);

        let ocean = build(&mut plugins, "Ocean");
        let count = census(&ocean);
        let brine = plugins.registry().find("Salt Water").unwrap();
        assert!(count(brine) > 300_000, "the ocean is mostly salt water");
        assert_eq!(count(WATER), 0, "and none of it fresh");
        assert!(count(SAND) > 10_000, "over a sandy bed");
        assert_eq!(count(SOIL) + count(STONE), 0);

        let desert = build(&mut plugins, "Desert");
        let count = census(&desert);
        assert_eq!(count(WATER), 0);
        assert!(count(SAND) > 5_000 && count(STONE) > 50_000);

        let caverns = build(&mut plugins, "Caverns");
        let count = census(&caverns);
        assert!(count(STONE) > 150_000, "mostly rock");
        assert!(count(EMPTY) > 120_000, "with the sky and the hollows");
        assert!(
            count(WATER) > 0 && count(LAVA) > 0,
            "pools in the deep pockets"
        );
    }

    #[test]
    fn a_world_that_fails_says_where_and_leaves_nothing_behind() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "bad.js",
                r#"globalThis.stash = null;
sandy.world({ name: "Half", generate: (w) => {
    globalThis.stash = w;
    w.fill(0, 0, 10, 10, "Stone");
    w.set(0, 0, "Unobtainium");
} });
sandy.world({ name: "Late", generate: (w) => stash.get(0, 0) });
"#,
            )
            .unwrap();
        let err = plugins.generate(0, 1).unwrap_err();
        assert!(err.contains("Unobtainium"), "{err}");
        assert!(err.contains("bad.js:5"), "{err}");

        // The canvas the failed script painted on is gone, and so a handle to
        // it kept from that run is no use to a later one.
        let err = plugins.generate(1, 1).unwrap_err();
        assert!(err.contains("already been built"), "{err}");

        // A world with no generate function is refused at registration.
        let err = plugins
            .load("bad.js", r#"sandy.world({ name: "Nothing" })"#)
            .unwrap_err();
        assert!(err.contains("generate"), "{err}");
    }

    #[test]
    fn noise_from_a_script_is_seeded_and_the_grid_is_by_row() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "noise.js",
                r#"
                const a = sandy.noise({ seed: 3, frequency: 0.05, octaves: 2 });
                const b = sandy.noise({ seed: 3, frequency: 0.05, octaves: 2 });
                const c = sandy.noise({ seed: 4, frequency: 0.05, octaves: 2 });
                assert(a.at(10, 20) === b.at(10, 20), "same seed, same noise");
                assert(a.at(10, 20) !== c.at(10, 20), "another seed, other noise");
                const g = a.grid(30, 25);
                assert(Math.abs(g[20][10] - a.at(10, 20)) < 1e-4, "rows then columns");
                assert(g[24][29] !== undefined && g[25] === undefined && g[0][30] === undefined);
                "#,
            )
            .unwrap();
        let err = plugins
            .load("noise.js", r#"sandy.noise({ kind: "static" })"#)
            .unwrap_err();
        assert!(err.contains("static"), "{err}");
    }

    #[test]
    fn math_random_is_the_games_own_and_follows_the_world_seed() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "dice.js",
                r#"
                sandy.world({ name: "Dice", generate: (w) => {
                    globalThis.rolls = [Math.random(), Math.random()];
                } });
                "#,
            )
            .unwrap();
        let rolls = |plugins: &mut Plugins, seed: u32| -> Vec<f64> {
            plugins.generate(0, seed).unwrap();
            plugins
                .context()
                .with(|ctx| ctx.globals().get::<_, Vec<f64>>("rolls").unwrap())
        };
        let a = rolls(&mut plugins, 7);
        let b = rolls(&mut plugins, 7);
        let c = rolls(&mut plugins, 8);
        assert_eq!(a.len(), 2);
        assert!(a.iter().all(|v| (0.0..1.0).contains(v)));
        assert_eq!(a, b, "the same seed rolls the same");
        assert_ne!(a, c);
    }

    #[test]
    fn the_sandbox_reaches_nothing_outside_the_engine() {
        let mut plugins = Plugins::new();
        plugins
            .load(
                "probe.js",
                r#"
                assert(typeof require === "undefined", "require");
                assert(typeof process === "undefined", "process");
                assert(typeof fetch === "undefined", "fetch");
                assert(typeof os === "undefined" && typeof std === "undefined", "quickjs-libc");
                assert(Math.sqrt(16) === 4, "Math is still there");
                assert(sandy.width > 0 && sandy.height > 0, "the grid size is known");
                assert(sandy.find("water") === 3, "built-in materials can be found");
                console.log("this goes to the log, not stdout", { and: "objects" }, [1, 2]);
                print("so does this");
                "#,
            )
            .unwrap();
    }
}
