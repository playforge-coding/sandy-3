//! The on-screen controls, built with [egui](https://docs.rs/egui).
//!
//! egui draws as its own pass over the finished scene (see
//! [`crate::gpu::State::render`]), so nothing here touches the world. The panel
//! is a material picker, a brush picker, the tools, a size, the clock (pause,
//! a single step and a speed), the world: a preset, a seed, the buttons
//! that build one and its temperature, and capture: a screenshot and a
//! recording, each with a format. The keyboard shortcuts in [`crate::app`] drive the very same
//! [`Controls`], which is what keeps the two in step.
//!
//! A material and a brush are picked together: the material is what a stroke
//! puts down and the brush is how. A tool is picked instead of them, and does
//! something else with the cursor.

use std::time::Duration;

use egui::{Color32, RichText, Stroke};

use crate::capture::{AnimationFormat, ImageFormat};
use crate::materials::{AMBIENT, EMPTY, MaterialId, Registry, SAND};
use crate::view::{Camera, MAX_ZOOM, MIN_ZOOM};

/// The most digits the seed box takes. Nine digits always fit a `u32`, and
/// that is more seeds than anyone will type.
const MAX_SEED_DIGITS: usize = 9;

/// A rolled seed is kept below this so it always fits the seed box.
const SEED_RANGE: u32 = 1_000_000_000;

/// A fresh seed, from a random number generator that is quick rather than
/// secure, which is all a world seed needs. The game opens on one of these
/// so it does not open on the same world every time, and the Random button
/// rolls another.
pub fn random_seed() -> u32 {
    fastrand::u32(..SEED_RANGE)
}

/// The smallest and largest brush the size slider offers, in cells. The
/// desktop world is three thousand cells across, so the largest is a
/// twentieth of it: enough to pour a lake or wall off a valley in a stroke or
/// two. A smaller world gets a smaller largest brush; see [`max_radius`].
pub const MIN_RADIUS: i32 = 1;
pub const MAX_RADIUS: i32 = 150;

/// The largest brush for a world `width` cells across: a twentieth of it, as
/// [`MAX_RADIUS`] is of the desktop grid, and never less than the smallest.
pub fn max_radius(width: u32) -> i32 {
    (width as i32 / 20).max(MIN_RADIUS)
}

/// How the panel is laid out: for a mouse, or for a finger.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    /// A touchscreen: buttons tall enough to land a thumb on, a panel that
    /// opens folded away so it does not cover a small screen, and no talk of
    /// keys.
    pub touch: bool,
    /// How far below the top of the window the panel opens, in points, to
    /// keep clear of a status bar or a notch.
    pub top_inset: f32,
}

impl Layout {
    /// A desktop window: a mouse, and nothing in the way at the top.
    pub const DESKTOP: Layout = Layout {
        touch: false,
        top_inset: 0.0,
    };
}

/// The slowest the world can be run, as a multiple of real time. Below a
/// quarter speed sand falls so slowly it looks stuck, and pausing does that job
/// better.
pub const MIN_SPEED: f64 = 0.25;

/// The fastest, as a multiple of real time. Four times is 240 ticks a second,
/// which a laptop GPU still keeps up with; past that the frame rate drops and
/// the world runs no faster anyway.
pub const MAX_SPEED: f64 = 4.0;

/// The coldest and hottest the temperature slider sets the world, in degrees
/// Celsius. Cold enough that dry ice keeps, and hot enough to boil the sea
/// and melt sulfur, while still short of where the trees catch on their own.
pub const MIN_AMBIENT: i32 = -100;
pub const MAX_AMBIENT: i32 = 200;

/// What a drag does. Most of the time it paints the chosen material with the
/// chosen brush; the wind tool instead blows a gust the way the cursor is
/// swept, without putting any cells down, and a plugin tool does whatever its
/// script says.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    /// Paint [`Controls::material`] with [`Controls::brush`].
    Paint,
    /// Blow wind the way the cursor sweeps.
    Wind,
    /// A tool a plugin registered, by its position in the tool list from
    /// [`crate::plugins::Plugins::names`].
    Plugin(usize),
}

/// The state the panel and the keyboard shortcuts share. egui reads and writes
/// it in place each frame, and [`crate::app`] pokes the same fields from its key
/// handler.
pub struct Controls {
    /// What a drag does: paint, blow wind, or run a plugin tool.
    pub tool: Tool,
    /// The material a stroke paints, when [`Controls::tool`] is
    /// [`Tool::Paint`]. [`EMPTY`] is the eraser.
    pub material: MaterialId,
    /// How a stroke paints, when [`Controls::tool`] is [`Tool::Paint`]: a
    /// position in the brush list from [`crate::plugins::Plugins::names`].
    /// Zero is the plain disk brush, since that is the first one built in.
    pub brush: usize,
    /// The size, in grid cells: the brush radius, or the wind tool's gust
    /// radius, or whatever a plugin makes of it.
    pub radius: i32,
    /// The largest the size slider goes to, from [`max_radius`] for the
    /// world's width. [`MAX_RADIUS`] until the world's size is known.
    pub max_radius: i32,
    /// Whether the world is frozen. Painting and the wind tool still work on a
    /// paused world; only the ticks stop.
    pub paused: bool,
    /// How fast the world runs, as a multiple of real time, between
    /// [`MIN_SPEED`] and [`MAX_SPEED`]. One is the usual sixty ticks a second.
    pub speed: f64,
    /// The world preset the next generation builds: a position in the world
    /// list from [`crate::plugins::Plugins::world_names`].
    pub world: usize,
    /// The world seed, kept as text so it can be typed into a box. It is
    /// parsed when a world is actually built; see [`Controls::seed_value`].
    pub seed: String,
    /// What a screenshot is saved as.
    pub screenshot_format: ImageFormat,
    /// What a recording is saved as. Read when the recording starts.
    pub recording_format: AnimationFormat,
    /// The zoom, and which part of the world the window shows. The wheel,
    /// a pinch and the keys move it as the panel's slider does.
    pub view: Camera,
    /// Whether the world is drawn by temperature rather than by material:
    /// cold blue through to white hot, over everything, air included.
    pub heat: bool,
    /// The world's temperature, in degrees Celsius, as the slider shows it.
    /// The world is the one that keeps it: [`crate::app`] copies it in here
    /// before the panel is drawn, so the slider follows a new world's
    /// climate or a script, and a move of the slider comes back in
    /// [`Actions::ambient`].
    pub ambient: i32,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            tool: Tool::Paint,
            material: SAND,
            brush: 0,
            radius: 8,
            max_radius: MAX_RADIUS,
            paused: false,
            speed: 1.0,
            world: 0,
            seed: random_seed().to_string(),
            screenshot_format: ImageFormat::default(),
            recording_format: AnimationFormat::default(),
            view: Camera::default(),
            heat: false,
            ambient: AMBIENT as i32,
        }
    }
}

impl Controls {
    /// The seed as a number: zero if the box is empty or holds anything that
    /// is not a `u32`.
    pub fn seed_value(&self) -> u32 {
        self.seed.trim().parse().unwrap_or(0)
    }

    /// Put a seed in the box, as the Random button does.
    pub fn set_seed(&mut self, seed: u32) {
        self.seed = seed.to_string();
    }

    /// Fit the size slider to a world `width` cells across, and the size to
    /// the slider.
    pub fn fit_to_width(&mut self, width: u32) {
        self.max_radius = max_radius(width);
        self.radius = self.radius.clamp(MIN_RADIUS, self.max_radius);
    }

    /// The rate the world should advance at this frame, as a multiple of real
    /// time: the chosen speed, or nothing at all while paused.
    pub fn rate(&self) -> f64 {
        if self.paused { 0.0 } else { self.speed }
    }

    /// Halve the speed, down to [`MIN_SPEED`].
    pub fn slower(&mut self) {
        self.speed = (self.speed / 2.0).max(MIN_SPEED);
    }

    /// Double the speed, up to [`MAX_SPEED`].
    pub fn faster(&mut self) {
        self.speed = (self.speed * 2.0).min(MAX_SPEED);
    }
}

/// What the panel's buttons asked for this frame. The keyboard shortcuts do the
/// same things directly, so this only carries what was clicked.
#[derive(Default)]
pub struct Actions {
    pub clear: bool,
    /// Advance the world by exactly one tick, pausing it first if it was
    /// running.
    pub step: bool,
    /// Build the chosen world from the seed in the box.
    pub generate: bool,
    /// Roll a fresh seed into the box and build the chosen world from it.
    pub randomize: bool,
    /// Save the next frame as a screenshot.
    pub screenshot: bool,
    /// Start a recording, or stop the one running.
    pub record: bool,
    /// The temperature the slider was moved to, in degrees Celsius, if it
    /// was moved.
    pub ambient: Option<i32>,
    /// Where the panel was drawn, in points: its title bar when it is
    /// folded away, the whole of it when open. A press inside it is the
    /// panel's, however egui feels about the pointer at that moment.
    pub panel: Option<egui::Rect>,
}

/// The names of what the plugins have registered, in the order
/// [`Controls::brush`], [`Tool::Plugin`] and [`Controls::world`] count them.
pub struct Names {
    pub brushes: Vec<String>,
    pub tools: Vec<String>,
    /// The letter that picks each tool from the keyboard, for the tools
    /// that have one, in the same order as `tools`.
    pub tool_keys: Vec<Option<char>>,
    pub worlds: Vec<String>,
}

/// The line of the help that says which letters pick which tools, or
/// nothing if no tool has a letter: "M picks Meteor, T picks Tsunami."
fn tool_key_help(names: &Names) -> String {
    let picks: Vec<String> = names
        .tools
        .iter()
        .zip(&names.tool_keys)
        .filter_map(|(name, key)| key.map(|key| format!("{key} picks {name}")))
        .collect();
    if picks.is_empty() {
        String::new()
    } else {
        format!(" {}.", picks.join(", "))
    }
}

/// Build the panel for this frame and report which buttons were hit.
///
/// `registry` is where the material swatches come from, `names` the plugin
/// brushes, tools and worlds, `recording` how long the recording has been
/// running if one is, `status` a line for the foot of the panel: what the
/// last plugin drop or capture did, or a hint, and `layout` whether it is
/// being used with a mouse or a finger.
pub fn draw(
    ctx: &egui::Context,
    c: &mut Controls,
    registry: &Registry,
    names: &Names,
    recording: Option<Duration>,
    status: &str,
    layout: Layout,
) -> Actions {
    let Names {
        brushes,
        tools,
        worlds,
        ..
    } = names;
    let mut actions = Actions::default();
    // Every button is a cell of the same grid, COLUMNS across, so the panel
    // is as wide as one row of cells and every section lines up with it.
    let (cell, text_size) = if layout.touch {
        (egui::vec2(96.0, 30.0), 13.0)
    } else {
        (egui::vec2(88.0, 20.0), 12.0)
    };

    // There are more materials than fit down most screens, so the panel
    // scrolls rather than running off the bottom of one. This is how tall
    // it can be, title bar and all: the window less a gap above and below.
    let room = (ctx.content_rect().height() - layout.top_inset - 16.0).max(120.0);
    // A window that is not resizable only ever grows from its default
    // size, so that starts as narrow as can be and as tall as there is
    // room for. The width then comes from what is in it, and the height
    // too when everything fits.
    let mut window = egui::Window::new("Sandy")
        .default_pos([8.0, 8.0 + layout.top_inset])
        .resizable(false)
        .default_size([0.0, room])
        .max_height(room);
    if layout.touch {
        // A phone's screen is small, so the panel opens folded away to its
        // title rather than covering the world.
        window = window.default_open(false);
    }
    let scroll = egui::ScrollArea::vertical();
    let shown = window.show(ctx, |ui| {
        scroll.show(ui, |ui| {
            let gap = if layout.touch { 6.0 } else { 4.0 };
            let spacing = ui.spacing_mut();
            spacing.item_spacing = egui::vec2(gap, gap);
            spacing.interact_size.y = cell.y;
            let width = COLUMNS as f32 * cell.x + (COLUMNS - 1) as f32 * gap;
            // Room for the slider, its number and its name on one line.
            spacing.slider_width = width - 2.0 * cell.x + 16.0;
            ui.set_width(width);
            let half = egui::vec2((width - gap) / 2.0, cell.y);

            heading(ui, "Material");
            let materials: Vec<(MaterialId, &str, Color32)> = registry
                .materials()
                .iter()
                .enumerate()
                .filter(|(_, info)| info.pickable())
                .map(|(id, info)| {
                    // Air is the eraser, and reads better under that name than
                    // under its own.
                    let id = id as MaterialId;
                    let name = if id == EMPTY { "Eraser" } else { info.name };
                    (id, name, to_color32(info.color))
                })
                .collect();
            // Only highlight the chosen material while painting is what a drag
            // would actually do.
            let choices = materials.iter().map(|&(id, name, fill)| Choice {
                name,
                fill: Some(fill),
                chosen: id == c.material && c.tool == Tool::Paint,
            });
            if let Some(index) = grid(ui, choices, cell, text_size) {
                c.material = materials[index].0;
                c.tool = Tool::Paint; // picking a material means painting
            }

            // The brushes go with the materials: one of each is chosen at a
            // time, and picking either means painting.
            heading(ui, "Brush");
            let choices = brushes.iter().enumerate().map(|(index, name)| Choice {
                name,
                fill: None,
                chosen: index == c.brush && c.tool == Tool::Paint,
            });
            if let Some(index) = grid(ui, choices, cell, text_size) {
                c.brush = index;
                c.tool = Tool::Paint;
            }

            // Wind first, then whatever the plugins add.
            heading(ui, "Tool");
            let wind = std::iter::once(Choice {
                name: "Wind",
                fill: None,
                chosen: c.tool == Tool::Wind,
            });
            let choices = wind.chain(tools.iter().enumerate().map(|(index, name)| Choice {
                name,
                fill: None,
                chosen: c.tool == Tool::Plugin(index),
            }));
            match grid(ui, choices, cell, text_size) {
                Some(0) => c.tool = Tool::Wind,
                Some(index) => c.tool = Tool::Plugin(index - 1),
                None => {}
            }
            let label = match c.tool {
                Tool::Paint => "Brush size",
                Tool::Wind => "Gust size",
                Tool::Plugin(_) => "Size",
            };
            ui.add(egui::Slider::new(&mut c.radius, MIN_RADIUS..=c.max_radius).text(label));

            // Time. The speed slider is logarithmic so that half speed and
            // double speed sit the same distance either side of one.
            heading(ui, "Time");
            ui.horizontal(|ui| {
                let label = if c.paused { "Resume" } else { "Pause" };
                if ui.add_sized(half, egui::Button::new(label)).clicked() {
                    c.paused = !c.paused;
                }
                actions.step |= ui
                    .add_sized(half, egui::Button::new("Step one tick"))
                    .clicked();
            });
            ui.add(
                egui::Slider::new(&mut c.speed, MIN_SPEED..=MAX_SPEED)
                    .logarithmic(true)
                    .suffix("x")
                    .text("Speed"),
            );

            // The view: how far in, about the middle of the window, and a way
            // back out to the whole world. The slider is logarithmic too, so
            // doubling is the same distance wherever it starts.
            heading(ui, "View");
            let mut zoom = c.view.zoom();
            if ui
                .add(
                    egui::Slider::new(&mut zoom, MIN_ZOOM..=MAX_ZOOM)
                        .logarithmic(true)
                        .suffix("x")
                        .text("Zoom"),
                )
                .changed()
            {
                c.view.set_zoom(zoom);
            }
            ui.horizontal(|ui| {
                if ui
                    .add_enabled_ui(!c.view.is_whole(), |ui| {
                        ui.add_sized(half, egui::Button::new("Fit the world"))
                    })
                    .inner
                    .clicked()
                {
                    c.view.reset();
                }
                // The heat view: the same world coloured by temperature, for
                // seeing what a torch or a lava pool is doing to the rock around
                // it.
                ui.checkbox(&mut c.heat, "Show heat");
            });

            // The world: which landscape, from which seed. Picking another
            // landscape builds it there and then, so the change can be seen
            // without a second click; so does pressing Enter in the seed box.
            heading(ui, "World");
            ui.horizontal(|ui| {
                if worlds.is_empty() {
                    ui.label(RichText::new("No world plugins").small().weak());
                } else {
                    c.world = c.world.min(worlds.len() - 1);
                    let before = c.world;
                    egui::ComboBox::from_id_salt("world")
                        .width(half.x)
                        .selected_text(&worlds[c.world])
                        .show_ui(ui, |ui| {
                            for (index, name) in worlds.iter().enumerate() {
                                ui.selectable_value(&mut c.world, index, name);
                            }
                        });
                    actions.generate |= c.world != before;
                }
                ui.label("Seed");
                // Whatever is left of the row.
                let left = width - ui.min_rect().width() - gap;
                let response = ui.add(
                    egui::TextEdit::singleline(&mut c.seed)
                        .char_limit(MAX_SEED_DIGITS)
                        .desired_width(left.max(cell.x / 2.0)),
                );
                actions.generate |=
                    response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            });
            // Digits only, so whatever is in the box parses as a seed.
            c.seed.retain(|ch| ch.is_ascii_digit());
            ui.horizontal(|ui| {
                actions.generate |= ui.add_sized(cell, egui::Button::new("Generate")).clicked();
                actions.randomize |= ui.add_sized(cell, egui::Button::new("Random")).clicked();
                actions.clear |= ui.add_sized(cell, egui::Button::new("Clear")).clicked();
            });
            // The world's own temperature: what the air settles at, and
            // everything else in time. Each landscape sets it when it is
            // built, so this sits under the buttons that build one. Only a
            // move of the slider is held to its range: a script may have
            // set the world hotter or colder than it goes, and showing
            // that should not change it.
            if ui
                .add(
                    egui::Slider::new(&mut c.ambient, MIN_AMBIENT..=MAX_AMBIENT)
                        .clamping(egui::SliderClamping::Edits)
                        .suffix("°C")
                        .text("Temperature"),
                )
                .changed()
            {
                actions.ambient = Some(c.ambient);
            }

            // Capture: a screenshot of the next frame, or a recording until
            // the button is pressed again, each in the format beside it. The
            // recording's format is fixed once it has started, so the box
            // is greyed out until it stops.
            heading(ui, "Capture");
            ui.horizontal(|ui| {
                actions.screenshot |= ui
                    .add_sized(half, egui::Button::new("Screenshot"))
                    .clicked();
                egui::ComboBox::from_id_salt("screenshot format")
                    .width(half.x)
                    .selected_text(c.screenshot_format.name())
                    .show_ui(ui, |ui| {
                        for format in ImageFormat::ALL {
                            ui.selectable_value(&mut c.screenshot_format, format, format.name());
                        }
                    });
            });
            ui.horizontal(|ui| {
                let label = match recording {
                    Some(t) => format!("Stop {:.1} s", t.as_secs_f64()),
                    None => "Record".to_string(),
                };
                actions.record |= ui.add_sized(half, egui::Button::new(label)).clicked();
                ui.add_enabled_ui(recording.is_none(), |ui| {
                    egui::ComboBox::from_id_salt("recording format")
                        .width(half.x)
                        .selected_text(c.recording_format.name())
                        .show_ui(ui, |ui| {
                            for format in AnimationFormat::ALL {
                                ui.selectable_value(&mut c.recording_format, format, format.name());
                            }
                        });
                });
            });

            // The help is folded away, since it is read once and then only
            // takes up room. The status line stays out where it can be seen.
            ui.separator();
            let help = if layout.touch {
                "Drag a finger to draw. Pick Wind and sweep to blow a gust. \
                 Pinch to zoom, and drag two fingers to look around."
                    .to_string()
            } else {
                // The tools' letters are the plugins' to give, so that part
                // of the help is made from what they registered.
                format!(
                    "Hold left mouse to draw. Pick Wind and sweep to blow a gust. \
                     Scroll or pinch to zoom, drag with the right button to look around, \
                     F fits the world again. \
                     Space pauses, . steps a tick, - and = change the speed. \
                     G builds the world again, R from a new seed. \
                     S takes a screenshot, V starts and stops a recording.{}",
                    tool_key_help(names)
                )
            };
            egui::CollapsingHeader::new("Help").show(ui, |ui| {
                ui.label(RichText::new(help).small().weak());
            });
            ui.label(RichText::new(status).small().weak());
        })
    });
    actions.panel = shown.map(|shown| shown.response.rect);

    actions
}

/// How many cells across the panel's grid is.
const COLUMNS: usize = 3;

/// One button in a [`grid`]: what it says, the colour it is filled with if
/// not the usual, and whether it is the one picked.
struct Choice<'a> {
    name: &'a str,
    fill: Option<Color32>,
    chosen: bool,
}

/// A section's name, in a little air above it in place of a separator line.
fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(2.0);
    ui.label(RichText::new(text).strong());
}

/// Lay out `choices` as buttons [`COLUMNS`] to a row, each `cell` in size,
/// and say which one was clicked, by its position. A name too long for its
/// cell is cut short and shown whole on hover.
fn grid<'a>(
    ui: &mut egui::Ui,
    choices: impl Iterator<Item = Choice<'a>>,
    cell: egui::Vec2,
    text_size: f32,
) -> Option<usize> {
    let mut clicked = None;
    let mut choices = choices.enumerate().peekable();
    while choices.peek().is_some() {
        ui.horizontal(|ui| {
            for (index, choice) in choices.by_ref().take(COLUMNS) {
                let text = RichText::new(choice.name).size(text_size);
                let mut button = match choice.fill {
                    Some(fill) => egui::Button::new(text.color(contrast(fill))).fill(fill),
                    None => egui::Button::new(text),
                }
                .truncate();
                if choice.chosen {
                    button = button.stroke(Stroke::new(2.0, Color32::WHITE));
                }
                let response = ui.add_sized(cell, button).on_hover_text(choice.name);
                if response.clicked() {
                    clicked = Some(index);
                }
            }
        });
    }
    clicked
}

/// A material's swatch colour as an egui [`Color32`].
fn to_color32(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Black or white text, whichever reads better over a swatch. Rec. 601 luma.
fn contrast(c: Color32) -> Color32 {
    let luma = 0.299 * c.r() as f32 + 0.587 * c.g() as f32 + 0.114 * c.b() as f32;
    if luma > 140.0 {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_halves_and_doubles_within_bounds() {
        let mut c = Controls::default();
        assert_eq!(c.rate(), 1.0);
        c.faster();
        assert_eq!(c.speed, 2.0);
        for _ in 0..10 {
            c.faster();
        }
        assert_eq!(c.speed, MAX_SPEED);
        for _ in 0..10 {
            c.slower();
        }
        assert_eq!(c.speed, MIN_SPEED);
    }

    #[test]
    fn the_seed_box_parses_to_a_number_or_to_zero() {
        let mut c = Controls::default();
        assert!(
            c.seed.len() <= MAX_SEED_DIGITS && c.seed.parse::<u32>().is_ok(),
            "the box opens on a seed that fits it: {:?}",
            c.seed
        );
        c.set_seed(42);
        assert_eq!(c.seed, "42");
        assert_eq!(c.seed_value(), 42);
        c.seed = " 7 ".to_string();
        assert_eq!(c.seed_value(), 7);
        c.seed = String::new();
        assert_eq!(c.seed_value(), 0);
        c.seed = "99999999999".to_string();
        assert_eq!(c.seed_value(), 0, "too big for a u32");
    }

    #[test]
    fn rolled_seeds_fit_the_box_and_are_not_all_the_same() {
        let seeds: Vec<u32> = (0..20).map(|_| random_seed()).collect();
        assert!(seeds.iter().all(|&s| s < SEED_RANGE));
        assert!(
            seeds.iter().any(|&s| s != seeds[0]),
            "twenty rolls all came up {}",
            seeds[0]
        );
    }

    #[test]
    fn the_largest_brush_follows_the_width_of_the_world() {
        assert_eq!(max_radius(3000), MAX_RADIUS);
        assert_eq!(max_radius(520), 26);
        assert_eq!(max_radius(10), MIN_RADIUS, "never below the smallest brush");
        let mut c = Controls {
            radius: 100,
            ..Controls::default()
        };
        c.fit_to_width(520);
        assert_eq!(c.max_radius, 26);
        assert_eq!(c.radius, 26, "a brush too big for the world is brought in");
        c.fit_to_width(3000);
        assert_eq!(c.radius, 26, "and one that fits is left alone");
    }

    #[test]
    fn the_help_lists_the_letters_the_plugins_gave_their_tools() {
        let mut names = Names {
            brushes: Vec::new(),
            tools: vec!["Torch".to_string(), "Meteor".to_string()],
            tool_keys: vec![None, None],
            worlds: Vec::new(),
        };
        assert_eq!(tool_key_help(&names), "", "no letters, nothing to say");
        names.tools.push("Tsunami".to_string());
        names.tool_keys = vec![None, Some('M'), Some('T')];
        assert_eq!(tool_key_help(&names), " M picks Meteor, T picks Tsunami.");
    }

    /// Draw the panel with no window behind it, a few frames running so
    /// that it has settled on its size, and say what was clicked and where
    /// it ended up.
    fn draw_headless(c: &mut Controls) -> Actions {
        let ctx = egui::Context::default();
        let registry = Registry::builtin();
        let names = Names {
            brushes: vec!["Disk".to_string()],
            tools: vec!["Torch".to_string(), "Meteor".to_string()],
            tool_keys: vec![None, Some('M')],
            worlds: vec!["Forest".to_string()],
        };
        let mut actions = Actions::default();
        for _ in 0..4 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1600.0, 2000.0),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                actions = draw(ui.ctx(), c, &registry, &names, None, "", Layout::DESKTOP);
            });
            // There is no renderer to hand the font atlas to.
            output.textures_delta.clear();
        }
        actions
    }

    #[test]
    fn the_temperature_slider_fits_the_panel_and_leaves_the_world_alone() {
        let mut c = Controls::default();
        assert_eq!(c.ambient, 20, "the panel opens on the default climate");
        let actions = draw_headless(&mut c);
        let panel = actions.panel.expect("the panel was drawn");
        // Three desktop buttons and the two gaps between them, and the
        // window's own edge around that. A row too long for the panel
        // pushes it wider.
        let row = COLUMNS as f32 * 88.0 + (COLUMNS - 1) as f32 * 4.0;
        assert!(
            panel.width() < row + 20.0,
            "the panel is as wide as its buttons and no wider: {}",
            panel.width()
        );
        assert_eq!(actions.ambient, None, "nobody moved the slider");

        // A script can set the world past either end of the slider. Showing
        // that must not pull it back into range, or the panel would undo
        // the script on the next frame.
        c.ambient = 900;
        let actions = draw_headless(&mut c);
        assert_eq!(c.ambient, 900);
        assert_eq!(actions.ambient, None);
    }

    #[test]
    fn pausing_stops_the_clock_and_keeps_the_speed() {
        let mut c = Controls::default();
        c.faster();
        c.paused = true;
        assert_eq!(c.rate(), 0.0);
        c.paused = false;
        assert_eq!(c.rate(), 2.0);
    }
}
