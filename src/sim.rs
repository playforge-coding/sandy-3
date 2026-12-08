//! The host side of the simulation: the buffers the world lives in, and the
//! order the kernels run in.
//!
//! There is no copy of the grid in main memory. The world is a buffer on the
//! GPU from the moment it is created, and the tick is a handful of kernel
//! launches over it. Nothing is read back, so nothing here ever has to wait
//! for the GPU.
//!
//! Everything goes through a CubeCL [`Client`], which is all this module
//! knows about what it is running on: the same launches run on Metal, Vulkan,
//! CUDA or a CPU, whichever [`crate::device`] settled on. A launch is queued
//! rather than run on the spot, and CubeCL hands the GPU a batch of them at a
//! time, so a tick costs the host next to nothing.

use std::sync::Once;

use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::prelude::{BufferArg, CubeCount, CubeDim};
use cubecl::server::Handle;

use crate::device::Gpu;
use crate::kernels::{self, GROUP_SMALL, GROUP_WIDE, MOVE_PASSES, PRESSURE_SWEEPS, SET_WORDS};
use crate::materials::{AMBIENT, EMPTY, MaterialId, Registry};

/// The simulation resolution a desktop runs at, in cells. The renderer
/// stretches the grid to fill the window, so these are logical sand grains
/// rather than screen pixels.
///
/// This is thirty-six times the area a comparable CPU engine runs comfortably,
/// which is most of the point of moving the tick onto the GPU. A phone gets a
/// smaller grid, shaped to its screen; see [`Grid::for_screen`].
pub const GRID_W: u32 = 3000;
pub const GRID_H: u32 = 1500;

/// How many cells a phone's grid has, near enough. A phone GPU has a fraction
/// of a desktop's memory bandwidth, and the wind's passes over the grid are
/// paid for in exactly that, so the world is cut to about an eighth of the
/// desktop one. On a mid-range phone that keeps a tick well inside a frame.
pub const MOBILE_CELLS: u32 = 600_000;

/// The size of the world, in cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
}

impl Grid {
    /// The grid a desktop runs: [`GRID_W`] by [`GRID_H`].
    pub const DESKTOP: Grid = Grid {
        width: GRID_W,
        height: GRID_H,
    };

    /// A grid of about [`MOBILE_CELLS`] cells in the shape of a screen
    /// `width` by `height` pixels, so a phone held upright gets a world that
    /// is taller than it is wide and nothing is stretched out of shape. Each
    /// side is an even number of cells, which suits the wind's two-by-two
    /// blocks, and never fewer than two.
    pub fn for_screen(width: u32, height: u32) -> Grid {
        let (width, height) = (width.max(1) as f64, height.max(1) as f64);
        let cells = MOBILE_CELLS as f64;
        let grid_h = (cells * height / width).sqrt();
        let grid_w = cells / grid_h;
        let even = |side: f64| ((side / 2.0).round() as u32 * 2).max(2);
        Grid {
            width: even(grid_w),
            height: even(grid_h),
        }
    }

    /// The wind grid, half the world each way: one wind cell over each
    /// two-by-two block of cells, with the last column and row covering a
    /// single cell if the world has an odd side. See [`kernels`] for why.
    pub fn wind(self) -> (u32, u32) {
        (self.width.div_ceil(2), self.height.div_ceil(2))
    }

    /// How many cells there are.
    pub fn cells(self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// The pair of grid buffers has to end a tick the way it started, or the
/// renderer would have to be told which one is live. One [`kernels::react`] pass
/// plus an odd number of movement passes is an even number of swaps, which is
/// what makes that true.
const _: () = assert!(
    MOVE_PASSES % 2 == 1,
    "MOVE_PASSES must be odd so a tick leaves the live world back in `cells`"
);

/// Bytes in one number of a field. Every buffer here is `u32` or `f32`.
const WORD: u64 = 4;

/// Word 7 of every material's props row, in id order: what each rests at and
/// how it holds and conducts heat. See [`kernels::thermal_word`].
fn thermal_table(registry: &Registry) -> Vec<u32> {
    registry
        .materials()
        .iter()
        .map(kernels::thermal_word)
        .collect()
}

/// One of the buffers the world lives in: where it is on the GPU, and how
/// many numbers it holds.
#[derive(Clone)]
pub struct Field {
    handle: Handle,
    len: usize,
}

impl Field {
    /// A buffer of `len` numbers with nothing written to it yet.
    fn empty(client: &Client, len: usize) -> Self {
        Field {
            handle: client.empty(len * WORD as usize),
            len,
        }
    }

    /// A buffer holding `words`.
    fn holding(client: &Client, words: Vec<u32>) -> Self {
        Field {
            len: words.len(),
            handle: client.create(Bytes::from_elems(words)),
        }
    }

    /// The buffer, as CubeCL knows it.
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// How many bytes it holds.
    pub fn bytes(&self) -> u64 {
        self.len as u64 * WORD
    }

    /// The buffer as a kernel takes it.
    fn arg(&self) -> BufferArg {
        // SAFETY: the length is the one the buffer was made with.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }

    /// The `count` numbers from the one at `start`, as a buffer of their
    /// own to read.
    fn slice(&self, start: usize, count: usize) -> Handle {
        debug_assert!(start + count <= self.len);
        self.handle
            .clone()
            .offset_start(start as u64 * WORD)
            .offset_end((self.len - start - count) as u64 * WORD)
    }
}

/// The buffers the renderer draws the world from; see
/// [`Simulation::fields`].
pub struct Fields {
    /// The world: one word per cell.
    pub cells: Field,
    /// The material table, for the colours.
    pub props: Field,
    /// The wind: two `f32` per wind cell, which a shader reads as a `vec2`.
    pub wind: Field,
    /// The tint the air carries: four `f32` per wind cell, a `vec4`.
    pub tint: Field,
}

/// A slanting line to cut a filled rectangle along, for
/// [`Simulation::fill_over`]: the line through two cells, and which side of
/// it is filled. Rows count downwards, so below is towards the floor. The
/// cells on the line itself are filled either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub from: (i32, i32),
    pub to: (i32, i32),
    pub below: bool,
}

/// One leg of a projectile's flight, and what it does if the leg ends in
/// something: see [`Simulation::shoot`]. Places are cells and radii are in
/// cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    /// Where the projectile is, which is where the last leg left it.
    pub from: (i32, i32),
    /// Where this leg takes it, if nothing is in the way.
    pub to: (i32, i32),
    /// What it is made of, and how big a blob of that it is.
    pub head: MaterialId,
    pub radius: i32,
    /// What it leaves behind it as it goes. [`EMPTY`] is nothing.
    pub trail: MaterialId,
    /// How far the blast reaches when it hits.
    pub blast: i32,
    /// What the heart of the blast turns everything into, and how far out
    /// that goes. Below zero is no heart at all.
    pub core: MaterialId,
    pub core_radius: i32,
    /// What the rest of the blast fills the air with.
    pub shell: MaterialId,
    /// The wind the blast throws outwards from its centre, in cells per
    /// tick.
    pub push: f32,
}

/// Enough groups of `side` threads each way to cover `width` by `height`
/// places, rounding up. The kernels all check their place against the grid,
/// which is what makes the rounding safe.
fn groups(width: u32, height: u32, side: u32) -> CubeCount {
    CubeCount::Static(width.div_ceil(side), height.div_ceil(side), 1)
}

pub struct Simulation {
    client: Client,

    pub width: u32,
    pub height: u32,
    /// The wind grid, half the world each way; see [`Grid::wind`].
    pub wind_width: u32,
    pub wind_height: u32,

    /// The world. This is the buffer the renderer reads, and it holds the live
    /// grid at every point outside [`Simulation::step`].
    cells: Field,
    /// The other half of the pair the passes bounce through. A kernel never
    /// reads and writes the same buffer, which is what lets the whole grid be
    /// stepped at once without the result depending on scheduling order.
    scratch: Field,
    /// What each material is, as [`crate::kernels::props_table`] lays it out.
    /// Also read by the renderer, for the colours. It has a row for every
    /// material there could ever be, so a plugin adding one is a write into
    /// this buffer rather than a new one.
    props: Field,
    /// What reacts with what, as [`crate::kernels::rules_table`] lays it
    /// out. Its length is the number of rules, so a plugin adding one means
    /// a new buffer.
    rules: Field,
    /// The wind: one velocity per wind cell, in grid cells per tick. The wind
    /// tool stamps into it, the fluid kernels move it along each tick, and it
    /// is the live field at every point outside [`Simulation::step`], the way
    /// `cells` is the live grid.
    wind: Field,
    /// The wind's other half, for the same reason `scratch` exists.
    wind_scratch: Field,
    /// The colour the air carries, premultiplied sRGB and a strength per
    /// wind cell: what a plume of smoke stains it with. It rides along with
    /// the wind and bounces through its own pair of buffers the same way.
    tint: Field,
    tint_scratch: Field,
    /// The pressure the solve is relaxing towards, kept between ticks so each
    /// tick starts from the last one's answer. The solve works in place, so
    /// there is no other half.
    pressure: Field,
    /// How much air each wind cell is gaining or losing, measured afresh by
    /// the first sweep of every tick's solve.
    divergence: Field,
    /// Where the ground starts in each column, as [`kernels::ground`] last
    /// found it: a word per column, written only when a survey is asked for.
    ground: Field,
    /// Where the last projectile flown hit, and whether it did: what
    /// [`kernels::fly`] leaves for [`kernels::burst`]. It never leaves the
    /// GPU.
    impact: Field,
    /// The sets of materials that have been asked about so far, each with
    /// the buffer a kernel reads it from; see [`Simulation::set`].
    sets: Vec<([u32; SET_WORDS], Field)>,

    /// Ticks elapsed. Feeds the kernels' randomness and the prevailing breeze,
    /// so it has to change every tick but never has to mean anything else.
    frame: u32,
    /// How many times the world has been emptied or replaced. Whatever was
    /// going on in the old world has no business carrying on in the new
    /// one, and this is how it finds out; see [`Simulation::epoch`].
    epoch: u32,
    /// Host-side randomness, used only to give each brush stroke a fresh grain.
    seed: u32,
    /// The world's ambient temperature, in the kelvin a cell holds: what the
    /// air pulls back to, and what anything with no temperature of its own is
    /// painted at.
    ambient: u32,
    /// Word 7 of every material's props row, kept here so a fill or a load
    /// can give each cell its material's own temperature without reading the
    /// table back. See [`kernels::thermal_word`].
    thermal: Vec<u32>,
}

impl Simulation {
    /// A fresh, empty world of `grid` cells whose kernels read the materials
    /// and rules in `registry`. [`Simulation::set_tables`] swaps those out
    /// later; the size is fixed for the life of the world.
    pub fn new(gpu: &Gpu, registry: &Registry, grid: Grid) -> Self {
        let client = gpu.client();
        let Grid { width, height } = grid;
        let (wind_width, wind_height) = grid.wind();
        let cell_count = grid.cells();
        let wind_count = (wind_width * wind_height) as usize;

        // Each buffer is an allocation of its own rather than a piece of one
        // of CubeCL's pools. They live as long as the world does and go back
        // to the driver when it is dropped, and it is what lets the renderer
        // bind one whole.
        let mut sim = client.memory_dedicated_allocation((), |_| Simulation {
            width,
            height,
            wind_width,
            wind_height,
            cells: Field::empty(&client, cell_count),
            scratch: Field::empty(&client, cell_count),
            props: Field::holding(&client, kernels::props_table(registry)),
            rules: Field::holding(&client, kernels::rules_table(registry)),
            wind: Field::empty(&client, wind_count * 2),
            wind_scratch: Field::empty(&client, wind_count * 2),
            tint: Field::empty(&client, wind_count * 4),
            tint_scratch: Field::empty(&client, wind_count * 4),
            pressure: Field::empty(&client, wind_count),
            divergence: Field::empty(&client, wind_count),
            ground: Field::empty(&client, width as usize),
            impact: Field::holding(&client, vec![0; 3]),
            sets: Vec::new(),
            frame: 0,
            epoch: 0,
            seed: 0x9e37_79b9,
            ambient: kernels::kelvin(AMBIENT),
            thermal: thermal_table(registry),
            client: client.clone(),
        });
        // A new buffer holds nothing in particular, so the world is made
        // calm and filled with air at the ambient temperature before anything
        // reads it. The scratch halves are written by a tick before it reads
        // them.
        sim.still();
        sim.fill_air();
        // The kernels are compiled once for the process, so only the first
        // world has anything to warm up.
        static WARMED: Once = Once::new();
        WARMED.call_once(|| sim.warm_up());
        sim
    }

    /// Launch every kernel once, so each is compiled now rather than on the
    /// first tick or in the middle of the first brush stroke, and a kernel
    /// that does not compile for this GPU stops the game here with the reason
    /// rather than leaving a world that silently never moves.
    ///
    /// None of it changes anything. A tick over a calm world of air is a
    /// tick in which nothing happens, and the tools are aimed off the edge
    /// of the world.
    fn warm_up(&mut self) {
        self.launch_tick(0, 0.0);
        let small = CubeDim::new_2d(GROUP_SMALL, GROUP_SMALL);
        let (off, one) = (-8, CubeCount::Static(1, 1, 1));
        let nothing = self.set(&[]);
        // SAFETY: as for `launch_tick`. Every place these are launched over
        // is off the grid, so nothing is read or written.
        unsafe {
            kernels::paint::launch_unchecked(
                &self.client,
                one.clone(),
                small,
                self.cells.arg(),
                self.width,
                self.height,
                0,
                0,
                off,
                off,
                0,
                0,
            );
            // A rectangle that ends before it starts has no cells in it.
            kernels::fill::launch_unchecked(
                &self.client,
                one.clone(),
                small,
                self.cells.arg(),
                self.width,
                0,
                0,
                1,
                1,
                0,
                0,
                0,
            );
            kernels::fill_over::launch_unchecked(
                &self.client,
                one.clone(),
                small,
                self.cells.arg(),
                nothing.arg(),
                self.width,
                0,
                0,
                1,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            kernels::heat::launch_unchecked(
                &self.client,
                one.clone(),
                small,
                self.cells.arg(),
                self.width,
                self.height,
                off,
                off,
                0,
                0,
            );
            // A projectile that is not there does not fly, and with nothing
            // hit there is nothing to burst.
            kernels::fly::launch_unchecked(
                &self.client,
                one.clone(),
                CubeDim::new_2d(1, 1),
                self.cells.arg(),
                self.props.arg(),
                self.impact.arg(),
                self.width,
                self.height,
                0,
                off,
                off,
                off,
                off,
                0,
                0,
                0,
                0,
            );
            kernels::burst::launch_unchecked(
                &self.client,
                one.clone(),
                small,
                self.cells.arg(),
                self.wind.arg(),
                self.props.arg(),
                self.impact.arg(),
                self.width,
                self.height,
                0,
                0,
                0,
                0,
                0,
                0.0,
            );
            kernels::gust::launch_unchecked(
                &self.client,
                one,
                small,
                self.wind.arg(),
                self.wind_width,
                self.wind_height,
                off,
                off,
                0,
                0.0,
                0.0,
            );
        }
        // The survey only writes its own buffer, so it is run for real.
        self.survey(&nothing);
        let touched = [
            &self.cells,
            &self.scratch,
            &self.wind,
            &self.wind_scratch,
            &self.tint,
            &self.tint_scratch,
            &self.pressure,
            &self.divergence,
            &self.ground,
            &self.impact,
        ];
        if let Err(err) = cubecl::future::block_on(
            self.client
                .sync_buffers(touched.into_iter().map(Field::handle)),
        ) {
            panic!(
                "the simulation kernels did not run on {}: {err}",
                self.client.name()
            );
        }
    }

    /// Put still air at the ambient temperature in every cell.
    fn fill_air(&self) {
        // SAFETY: `flood` checks its place against the grid, and `cells`
        // holds a word for every cell of it.
        unsafe {
            kernels::flood::launch_unchecked(
                &self.client,
                groups(self.width, self.height, GROUP_WIDE),
                CubeDim::new_2d(GROUP_WIDE, GROUP_WIDE),
                self.cells.arg(),
                self.width,
                self.height,
                self.air_word(),
            );
        }
    }

    /// An empty cell at the ambient temperature.
    fn air_word(&self) -> u32 {
        self.ambient << kernels::TEMP_SHIFT
    }

    /// The temperature a freshly painted cell of `material` is at, in kelvin:
    /// the material's own if it has one, otherwise the air's.
    fn painted_kelvin(&self, material: MaterialId) -> u32 {
        let rest = self
            .thermal
            .get(material as usize)
            .map_or(kernels::AMBIENT_TEMP, |word| word & kernels::TEMP_MAX);
        if rest == kernels::AMBIENT_TEMP {
            self.ambient
        } else {
            rest
        }
    }

    /// The world's ambient temperature, in degrees Celsius.
    pub fn ambient(&self) -> f32 {
        kernels::celsius(self.ambient)
    }

    /// Set the ambient temperature, in degrees Celsius. The air drifts to it
    /// over a few seconds, and the ground, the water and whatever else holds
    /// to no temperature of its own over a minute or so; what is painted or
    /// loaded from now on starts there.
    pub fn set_ambient(&mut self, celsius: f32) {
        self.ambient = kernels::kelvin(celsius);
    }

    /// The buffers the renderer draws from: the world, the material table
    /// for its colours, the wind, and the tint the air carries. None of them
    /// is ever replaced, so the renderer asks once.
    pub fn fields(&self) -> Fields {
        Fields {
            cells: self.cells.clone(),
            props: self.props.clone(),
            wind: self.wind.clone(),
            tint: self.tint.clone(),
        }
    }

    /// The client the world's buffers belong to, for the renderer to reach
    /// them through.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// How many ticks the world has run.
    pub fn ticks(&self) -> u32 {
        self.frame
    }

    /// How many times the world has been emptied or replaced, by
    /// [`Simulation::clear`] or [`Simulation::load`]. Anything that goes on
    /// over many ticks, a wave half way across the world say, keeps the
    /// number it started under and gives up when it changes.
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// The size of the world.
    pub fn grid(&self) -> Grid {
        Grid {
            width: self.width,
            height: self.height,
        }
    }

    /// A fresh grain for a brush stroke or a load, so painting twice over the
    /// same spot does not come out with the same speckle.
    fn next_seed(&mut self) -> u32 {
        self.seed = self
            .seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.seed
    }

    /// The word a cell holds for `material` at `index`: the id in the low
    /// byte, a grain above it, above that the way a liquid is heading, both
    /// from `seed`, and above that the temperature, the way
    /// [`kernels::paint`] makes one.
    fn cell_word(seed: u32, index: u32, material: MaterialId, kelvin: u32) -> u32 {
        let grain = kernels::hash(seed.wrapping_add(index.wrapping_mul(2_654_435_761))) & 511;
        material as u32 | (grain << 8) | (kelvin << kernels::TEMP_SHIFT)
    }

    /// Fill a rectangle, both corners included and in either order, with
    /// `material`, clipped to the grid: a floor for a test, or a pool. It is
    /// filled on the GPU, with a grain given to each cell as a brush stroke
    /// gives one, so nothing is uploaded however big the rectangle.
    pub fn fill(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, material: MaterialId) {
        let (x0, x1) = (x0.min(x1).max(0), x0.max(x1).min(self.width as i32 - 1));
        let (y0, y1) = (y0.min(y1).max(0), y0.max(y1).min(self.height as i32 - 1));
        if x0 > x1 || y0 > y1 {
            return;
        }
        let (x0, y0, x1, y1) = (x0 as u32, y0 as u32, x1 as u32, y1 as u32);
        let seed = self.next_seed();
        let kelvin = self.painted_kelvin(material);
        // SAFETY: the rectangle has just been clipped to the grid, `fill`
        // writes nothing outside it, and `cells` holds a word for every
        // cell of the grid.
        unsafe {
            kernels::fill::launch_unchecked(
                &self.client,
                groups(x1 - x0 + 1, y1 - y0 + 1, GROUP_WIDE),
                CubeDim::new_2d(GROUP_WIDE, GROUP_WIDE),
                self.cells.arg(),
                self.width,
                seed,
                kelvin,
                x0,
                y0,
                x1,
                y1,
                material as u32,
            );
        }
    }

    /// [`Simulation::fill`], but only over cells holding one of the materials
    /// in `over`; anything else in the rectangle is left as it is. With a
    /// `cut`, only the part of the rectangle on one side of a slanting line
    /// is filled, which makes a rectangle into a slope. The rectangle is
    /// given as two opposite corners, each an `(x, y)`.
    pub fn fill_over(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        material: MaterialId,
        over: &[MaterialId],
        cut: Option<Cut>,
    ) {
        let ((x0, y0), (x1, y1)) = (from, to);
        let (x0, x1) = (x0.min(x1).max(0), x0.max(x1).min(self.width as i32 - 1));
        let (y0, y1) = (y0.min(y1).max(0), y0.max(y1).min(self.height as i32 - 1));
        if x0 > x1 || y0 > y1 {
            return;
        }
        // The kernel wants the line as the rows where it crosses the two
        // sides of the clipped rectangle. A line that never crosses them,
        // because it is upright, cuts nothing off.
        let (cut0, cut1, side) = match cut {
            Some(cut) if cut.from.0 != cut.to.0 => {
                let far = 8 * self.height as i32;
                let row = |x: i32| {
                    let along = f64::from(x - cut.from.0) / f64::from(cut.to.0 - cut.from.0);
                    let y = f64::from(cut.from.1) + f64::from(cut.to.1 - cut.from.1) * along;
                    (y.round() as i32).clamp(-far, far)
                };
                (row(x0), row(x1), if cut.below { 1 } else { -1 })
            }
            _ => (0, 0, 0),
        };
        let (x0, y0, x1, y1) = (x0 as u32, y0 as u32, x1 as u32, y1 as u32);
        let seed = self.next_seed();
        let kelvin = self.painted_kelvin(material);
        let over = self.set(over);
        // SAFETY: as for `fill`, and `over` holds a bit for every id a cell
        // could hold.
        unsafe {
            kernels::fill_over::launch_unchecked(
                &self.client,
                groups(x1 - x0 + 1, y1 - y0 + 1, GROUP_WIDE),
                CubeDim::new_2d(GROUP_WIDE, GROUP_WIDE),
                self.cells.arg(),
                over.arg(),
                self.width,
                seed,
                kelvin,
                x0,
                y0,
                x1,
                y1,
                material as u32,
                cut0,
                cut1,
                side,
            );
        }
    }

    /// A set of materials as a kernel reads one: a buffer with a bit for
    /// every id. There are only ever a handful of different sets, the same
    /// few asked for tick after tick, so each is made once and kept.
    fn set(&mut self, materials: &[MaterialId]) -> Field {
        let mut bits = [0u32; SET_WORDS];
        for &material in materials {
            bits[material as usize / 32] |= 1 << (material % 32);
        }
        if let Some((_, field)) = self.sets.iter().find(|(known, _)| *known == bits) {
            return field.clone();
        }
        let client = &self.client;
        let field =
            client.memory_dedicated_allocation((), |_| Field::holding(client, bits.to_vec()));
        self.sets.push((bits, field.clone()));
        field
    }

    /// Where the ground starts in every column, read back: for each one from
    /// the left, the row of the top of whatever is piled on the floor there,
    /// rock, sand and water alike, or the world's height if nothing is. The
    /// materials in `through` are not counted as ground; see
    /// [`kernels::ground`].
    ///
    /// The columns are climbed on the GPU and only the answer comes back, a
    /// number a column, but it still waits for the GPU to catch up. So this
    /// is for the moment something is set going, a click, and not for every
    /// tick of it.
    pub fn read_ground(&mut self, through: &[MaterialId]) -> Result<Vec<u32>, String> {
        let through = self.set(through);
        self.survey(&through);
        self.read(self.ground.handle.clone())
    }

    /// Launch the survey, leaving the answer in `ground`.
    fn survey(&self, through: &Field) {
        // SAFETY: `ground` checks its column against the width, climbs no
        // higher than the top row, and `ground` holds a word per column.
        unsafe {
            kernels::ground::launch_unchecked(
                &self.client,
                CubeCount::Static(self.width.div_ceil(GROUP_WIDE), 1, 1),
                CubeDim::new_1d(GROUP_WIDE),
                self.cells.arg(),
                self.props.arg(),
                through.arg(),
                self.ground.arg(),
                self.width,
                self.height,
            );
        }
    }

    /// The whole world, read back: one word per cell from the top left, the
    /// material in the low byte. This waits for the GPU to catch up, which
    /// nothing in a frame ever does; it is for scripts and tests.
    pub fn read_cells(&self) -> Result<Vec<u32>, String> {
        self.read(self.cells.handle.clone())
    }

    /// One cell, read back: the material in the low byte, or `None` off the
    /// grid.
    pub fn read_cell(&self, x: i32, y: i32) -> Result<Option<u32>, String> {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return Ok(None);
        }
        let index = (y as u32 * self.width + x as u32) as usize;
        Ok(self.read(self.cells.slice(index, 1))?.first().copied())
    }

    /// The wind, read back: one `[x, y]` velocity per wind cell in grid cells
    /// per tick, laid out like the wind grid, which is `wind_width` across and
    /// `wind_height` down with one cell over each two-by-two block of the
    /// world.
    pub fn read_wind(&self) -> Result<Vec<[f32; 2]>, String> {
        self.read(self.wind.handle.clone())
    }

    /// The tint the air carries, read back: one premultiplied sRGB
    /// `[r, g, b, strength]` per wind cell, laid out like the wind.
    #[cfg(test)]
    pub fn read_tint(&self) -> Result<Vec<[f32; 4]>, String> {
        self.read(self.tint.handle.clone())
    }

    /// A buffer, or a piece of one, read back into main memory, blocking
    /// until the GPU has caught up.
    fn read<T: bytemuck::Pod>(&self, handle: Handle) -> Result<Vec<T>, String> {
        let bytes = self
            .client
            .read_one(handle)
            .map_err(|err| format!("could not read the world back: {err}"))?;
        Ok(bytemuck::pod_collect_to_vec(&bytes))
    }

    /// Replace the materials and rules the kernels read with those in
    /// `registry`. This is how a plugin's material gets into the world: the
    /// props table is rewritten in place, since it always has a row for every
    /// possible id, and the rules table is made again at its new length.
    /// Cells already in the world keep their ids, so a material that was
    /// retuned changes on the spot.
    pub fn set_tables(&mut self, registry: &Registry) {
        self.client.write(
            &self.props.handle,
            Bytes::from_elems(kernels::props_table(registry)),
        );
        self.thermal = thermal_table(registry);
        let client = &self.client;
        self.rules = client.memory_dedicated_allocation((), |_| {
            Field::holding(client, kernels::rules_table(registry))
        });
    }

    /// Advance the world by one tick.
    pub fn step(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        // The prevailing breeze eases through a slow sine, swelling, dropping
        // and gently reversing, rather than snapping direction on a timer.
        let breeze = kernels::AMBIENT_MAX * (self.frame as f32 * kernels::AMBIENT_RATE).sin();
        self.launch_tick(self.frame, breeze);
    }

    /// The launches that make up a tick, in order, for tick number `frame`
    /// with the prevailing wind at `breeze`.
    fn launch_tick(&self, frame: u32, breeze: f32) {
        let client = &self.client;
        let (width, height) = (self.width, self.height);
        let (wind_w, wind_h) = (self.wind_width, self.wind_height);

        let wide = CubeDim::new_2d(GROUP_WIDE, GROUP_WIDE);
        let small = CubeDim::new_2d(GROUP_SMALL, GROUP_SMALL);
        let whole = groups(width, height, GROUP_WIDE);
        // A block covers two cells each way, and the shifted pass needs one more
        // of them along each axis to reach the far edge.
        let blocks = groups(width / 2 + 1, height / 2 + 1, GROUP_SMALL);
        let air = groups(wind_w, wind_h, GROUP_WIDE);
        // Half a row wide, since each pass of the solve touches every other
        // cell along a row.
        let half_air = groups(wind_w.div_ceil(2), wind_h, GROUP_WIDE);

        // SAFETY: the kernels are launched without CubeCL's bounds checks,
        // which at millions of cells a tick are real work, because they do
        // their own. Every cell index is tested against the width and height
        // passed here or clamped into them, and each buffer holds what those
        // sizes say it does. A material id is masked to eight bits against a
        // props table that always has a row for every id and one more, a
        // material's rules are a run the props row points at inside the
        // rules table, and a rule's chance is never zero.
        unsafe {
            // The wind first, so the grid moves in this tick's air. It goes
            // out through `wind_scratch` in the swirl and comes back into
            // `wind` in the flow, and the solve and the projection then work
            // on it in place, so the live field is in the same buffer at the
            // end of a tick as at the start. The tint takes the same trip.
            kernels::swirl::launch_unchecked(
                client,
                air.clone(),
                wide,
                self.wind.arg(),
                self.wind_scratch.arg(),
                self.tint.arg(),
                self.tint_scratch.arg(),
                wind_w,
                wind_h,
            );
            kernels::flow::launch_unchecked(
                client,
                air.clone(),
                wide,
                self.wind_scratch.arg(),
                self.wind.arg(),
                self.cells.arg(),
                self.props.arg(),
                self.tint_scratch.arg(),
                self.tint.arg(),
                wind_w,
                wind_h,
                width,
                height,
            );
            // Red then black. The first sweep of a tick measures the
            // divergence as it goes, and its first pass lets some of the old
            // answer go; every pass after that keeps the whole of it and
            // reads the divergence back.
            for pass in 0..PRESSURE_SWEEPS * 2 {
                let carry = if pass == 0 {
                    kernels::PRESSURE_CARRY
                } else {
                    1.0
                };
                kernels::pressure::launch_unchecked(
                    client,
                    half_air.clone(),
                    wide,
                    self.pressure.arg(),
                    self.divergence.arg(),
                    self.wind.arg(),
                    wind_w,
                    wind_h,
                    carry,
                    pass as u32 % 2,
                    u32::from(pass < 2),
                );
            }
            kernels::project::launch_unchecked(
                client,
                air,
                wide,
                self.wind.arg(),
                self.pressure.arg(),
                self.cells.arg(),
                self.props.arg(),
                wind_w,
                wind_h,
                width,
                height,
            );

            kernels::react::launch_unchecked(
                client,
                whole,
                wide,
                self.cells.arg(),
                self.scratch.arg(),
                self.rules.arg(),
                self.props.arg(),
                width,
                height,
                frame,
                self.ambient,
            );
            // Pass zero picks up what `react` left in `scratch` and puts it
            // back in `cells`; from there they alternate. With an odd number
            // of passes the last one lands in `cells` again.
            for pass in 0..MOVE_PASSES {
                let (src, dst) = if pass % 2 == 0 {
                    (&self.scratch, &self.cells)
                } else {
                    (&self.cells, &self.scratch)
                };
                kernels::movement::launch_unchecked(
                    client,
                    blocks.clone(),
                    small,
                    src.arg(),
                    dst.arg(),
                    self.props.arg(),
                    self.wind.arg(),
                    width,
                    height,
                    frame,
                    pass as u32,
                    breeze,
                );
            }
        }
    }

    /// As many groups as cover the square a brush of `radius` does.
    fn brush_groups(radius: i32) -> CubeCount {
        let side = radius as u32 * 2 + 1;
        groups(side, side, GROUP_SMALL)
    }

    /// Stamp a filled circle of `material` into the world. Painting
    /// [`crate::materials::EMPTY`] erases.
    pub fn paint_disk(&mut self, cx: i32, cy: i32, radius: i32, material: MaterialId) {
        let radius = radius.max(0);
        let seed = self.next_seed();
        let kelvin = self.painted_kelvin(material);
        // SAFETY: `paint` checks its place against the grid, and `cells`
        // holds a word for every cell of it.
        unsafe {
            kernels::paint::launch_unchecked(
                &self.client,
                Self::brush_groups(radius),
                CubeDim::new_2d(GROUP_SMALL, GROUP_SMALL),
                self.cells.arg(),
                self.width,
                self.height,
                seed,
                kelvin,
                cx,
                cy,
                radius,
                material as u32,
            );
        }
    }

    /// Warm or cool a filled circle of the world by `degrees` at its centre,
    /// fading to nothing at the rim: the heat tool. Negative cools. Every
    /// cell in the circle is touched, the air included, and nothing goes
    /// below absolute zero or above the hottest a cell can hold.
    pub fn heat_disk(&mut self, cx: i32, cy: i32, radius: i32, degrees: f32) {
        let push = degrees.round() as i32;
        if push == 0 {
            return;
        }
        let radius = radius.max(0);
        // SAFETY: `heat` checks its place against the grid, and `cells`
        // holds a word for every cell of it.
        unsafe {
            kernels::heat::launch_unchecked(
                &self.client,
                Self::brush_groups(radius),
                CubeDim::new_2d(GROUP_SMALL, GROUP_SMALL),
                self.cells.arg(),
                self.width,
                self.height,
                cx,
                cy,
                radius,
                push,
            );
        }
    }

    /// A cell word for `material` with no grain in it yet: the id, and above
    /// it the temperature a cell of it is painted at.
    fn bare_word(&self, material: MaterialId) -> u32 {
        material as u32 | (self.painted_kelvin(material) << kernels::TEMP_SHIFT)
    }

    /// Fly a projectile along one leg of its flight, and set it off if the
    /// leg ends in something.
    ///
    /// The projectile is the blob of `shot.head` around `shot.from`, which
    /// the caller painted to launch it and the last leg left where it is. If
    /// there is no such blob, because it has already hit something, nothing
    /// happens: whoever is flying it can go on calling this for every tick
    /// of the path it worked out and never has to be told how it ended,
    /// which matters because finding out would mean reading the world back.
    /// See [`kernels::fly`] and [`kernels::burst`].
    pub fn shoot(&mut self, shot: &Shot) {
        let radius = shot.radius.max(0);
        let blast = shot.blast.max(0);
        let seed = self.next_seed();
        // SAFETY: `fly` and `burst` check every place they touch against the
        // grid, `impact` holds the three words they pass between them, and
        // the wind grid is half the world each way, rounded up, which is
        // how `burst` finds a block's wind cell.
        unsafe {
            kernels::fly::launch_unchecked(
                &self.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(1, 1),
                self.cells.arg(),
                self.props.arg(),
                self.impact.arg(),
                self.width,
                self.height,
                seed,
                shot.from.0,
                shot.from.1,
                shot.to.0,
                shot.to.1,
                radius,
                self.bare_word(shot.head),
                self.bare_word(shot.trail),
                self.bare_word(EMPTY),
            );
            kernels::burst::launch_unchecked(
                &self.client,
                Self::brush_groups(blast),
                CubeDim::new_2d(GROUP_SMALL, GROUP_SMALL),
                self.cells.arg(),
                self.wind.arg(),
                self.props.arg(),
                self.impact.arg(),
                self.width,
                self.height,
                seed,
                blast,
                shot.core_radius.min(blast),
                self.bare_word(shot.core),
                self.bare_word(shot.shell),
                shot.push,
            );
        }
    }

    /// Blow a gust into a filled circle of the wind field: one sweep of the wind
    /// tool. The circle is in cells of the world, like the brush; `dvx`/`dvy`
    /// are the velocity to add at the centre, in cells per tick, the same
    /// units [`kernels::AMBIENT_MAX`] is measured in; the field itself never
    /// goes past [`kernels::WIND_MAX`].
    pub fn add_wind_disk(&mut self, cx: i32, cy: i32, radius: i32, dvx: f32, dvy: f32) {
        if dvx == 0.0 && dvy == 0.0 {
            return;
        }
        // The wind grid is half the world each way, so the circle is halved
        // to land on it, rounding the radius up so a small gust is not lost.
        let radius = (radius.max(0) + 1) / 2;
        // SAFETY: `gust` checks its place against the wind grid, and `wind`
        // holds a velocity for every cell of it.
        unsafe {
            kernels::gust::launch_unchecked(
                &self.client,
                Self::brush_groups(radius),
                CubeDim::new_2d(GROUP_SMALL, GROUP_SMALL),
                self.wind.arg(),
                self.wind_width,
                self.wind_height,
                cx.div_euclid(2),
                cy.div_euclid(2),
                radius,
                dvx,
                dvy,
            );
        }
    }

    /// Replace the whole world with `cells`, one material per cell from the
    /// top left, as a world generator hands them over. The weather is stilled
    /// as [`Simulation::clear`] stills it, so a fresh world starts calm.
    ///
    /// Each cell is given a grain the way the brush gives one, from a seed
    /// that changes every load, so two loads of the same landscape do not
    /// look identical down to the speckle, and starts at its material's own
    /// temperature or the ambient one, as a painted cell does.
    pub fn load(&mut self, cells: &[MaterialId]) {
        assert_eq!(
            cells.len(),
            (self.width * self.height) as usize,
            "a loaded world must be exactly the size of the grid"
        );
        let seed = self.next_seed();
        let kelvin: Vec<u32> = (0..self.thermal.len())
            .map(|id| self.painted_kelvin(id as MaterialId))
            .collect();
        let words: Vec<u32> = cells
            .iter()
            .enumerate()
            .map(|(index, &material)| {
                let kelvin = kelvin
                    .get(material as usize)
                    .copied()
                    .unwrap_or(self.ambient);
                Self::cell_word(seed, index as u32, material, kelvin)
            })
            .collect();
        self.still();
        self.client
            .write(&self.cells.handle, Bytes::from_elems(words));
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Empty the world and still the weather. The air is left at the ambient
    /// temperature.
    pub fn clear(&mut self) {
        self.still();
        self.fill_air();
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Still the weather: no wind, no tint, and no pressure, or the next
    /// tick would start by pushing the still air around to suit a wind that
    /// is no longer there.
    fn still(&self) {
        // SAFETY: `still` checks its place against the wind grid, and each
        // of the three buffers holds what it needs for every cell of it.
        unsafe {
            kernels::still::launch_unchecked(
                &self.client,
                groups(self.wind_width, self.wind_height, GROUP_WIDE),
                CubeDim::new_2d(GROUP_WIDE, GROUP_WIDE),
                self.wind.arg(),
                self.tint.arg(),
                self.pressure.arg(),
                self.wind_width,
                self.wind_height,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::{EMPTY, LAVA, SAND, SOIL, STONE, WATER};

    /// The GPU, with no window attached. The tests run the very kernels the
    /// game runs, on real hardware, because that is the only place the physics
    /// actually happens. A machine with no usable adapter cannot run them.
    fn headless() -> &'static Gpu {
        Gpu::get().expect("no GPU to run the kernels on")
    }

    /// The world, read back.
    fn snapshot(sim: &Simulation) -> World {
        World {
            width: sim.width,
            height: sim.height,
            cells: sim.read_cells().expect("read the world back"),
        }
    }

    /// The wind, read back.
    fn wind(sim: &Simulation) -> Vec<[f32; 2]> {
        sim.read_wind().expect("read the wind back")
    }

    struct World {
        width: u32,
        height: u32,
        cells: Vec<u32>,
    }

    impl World {
        fn at(&self, x: u32, y: u32) -> MaterialId {
            (self.cells[(y * self.width + x) as usize] & 0xff) as MaterialId
        }

        /// The temperature at a cell, in degrees Celsius.
        fn degrees(&self, x: i32, y: i32) -> f32 {
            let word = self.cells[(y as u32 * self.width + x as u32) as usize];
            kernels::celsius(kernels::cell_kelvin(word))
        }

        /// The sum of the temperatures in a rectangle, both corners
        /// included, in kelvin: how much heat is in it, with every cell
        /// counted the same.
        fn heat_in(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> u64 {
            (y0..=y1)
                .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
                .map(|(x, y)| {
                    u64::from(kernels::cell_kelvin(
                        self.cells[(y as u32 * self.width + x as u32) as usize],
                    ))
                })
                .sum()
        }

        fn count(&self, material: MaterialId) -> usize {
            self.cells
                .iter()
                .filter(|cell| (*cell & 0xff) as MaterialId == material)
                .count()
        }

        /// Where the middle of all the `material` in the world sits, left to
        /// right. Panics if there is none, since a test asking this of an empty
        /// world has already gone wrong.
        fn mean_x(&self, material: MaterialId) -> f64 {
            let places: Vec<u32> = (0..self.height)
                .flat_map(|y| (0..self.width).map(move |x| (x, y)))
                .filter(|&(x, y)| self.at(x, y) == material)
                .map(|(x, _)| x)
                .collect();
            assert!(!places.is_empty(), "no {material} left to measure");
            places.iter().map(|&x| x as f64).sum::<f64>() / places.len() as f64
        }

        /// The topmost row holding `material`, or `None` if there is none.
        fn highest(&self, material: MaterialId) -> Option<u32> {
            (0..self.height).find(|&y| (0..self.width).any(|x| self.at(x, y) == material))
        }

        /// The bottommost row holding `material`.
        fn lowest(&self, material: MaterialId) -> Option<u32> {
            (0..self.height)
                .rev()
                .find(|&y| (0..self.width).any(|x| self.at(x, y) == material))
        }
    }

    /// The middle column, and the row the floor is laid along. The tests put
    /// things a fixed height above the floor rather than at a fixed row, so a
    /// taller world does not mean a longer fall and more ticks to wait.
    const CX: i32 = GRID_W as i32 / 2;
    const FLOOR: i32 = GRID_H as i32 - 4;

    /// Lay a solid floor one row above the bottom, so a test can tell material
    /// settling on the ground from material piling up against the world's edge.
    fn floor(sim: &mut Simulation, material: MaterialId) {
        for x in (0..GRID_W as i32).step_by(8) {
            sim.paint_disk(x, FLOOR, 5, material);
        }
    }

    /// A pool of `material` on the floor, `depth` deep and `half` cells
    /// either side of the middle, walled in so it stays that deep. A liquid
    /// left to itself spreads out across the whole floor in a few seconds,
    /// so a test that needs to drop something into a pool wants one of these.
    fn basin(sim: &mut Simulation, half: i32, depth: i32, material: MaterialId) {
        basin_at(sim, CX, half, depth, material);
    }

    /// [`basin`], centred on column `cx` rather than the middle.
    fn basin_at(sim: &mut Simulation, cx: i32, half: i32, depth: i32, material: MaterialId) {
        let rim = FLOOR - 6;
        sim.fill(cx - half - 4, rim - depth - 20, cx - half, FLOOR, STONE);
        sim.fill(cx + half, rim - depth - 20, cx + half + 4, FLOOR, STONE);
        sim.fill(cx - half + 1, rim - depth, cx + half - 1, rim, material);
    }

    fn run(sim: &mut Simulation, ticks: usize) {
        for _ in 0..ticks {
            sim.step();
        }
    }

    /// The wind over the cell at `x`, `y`, from a field read back. The wind
    /// grid is half the world each way.
    fn wind_at(field: &[[f32; 2]], x: u32, y: u32) -> [f32; 2] {
        let (wind_w, _) = Grid::DESKTOP.wind();
        field[((y / 2) * wind_w + x / 2) as usize]
    }

    /// The built-in tables with the built-in plugins loaded on top, for a test
    /// that needs a material a script adds.
    fn with_plugins() -> Registry {
        let mut plugins = crate::plugins::Plugins::new();
        plugins.load_builtin();
        plugins.registry().clone()
    }

    #[test]
    fn a_phone_grid_takes_the_shape_of_its_screen() {
        // Upright, the world is taller than it is wide, and holds about the
        // budget of cells whatever the shape.
        let phone = Grid::for_screen(1080, 2400);
        assert!(phone.height > phone.width * 2, "{phone:?} is not upright");
        let cells = phone.cells() as f64;
        let budget = f64::from(MOBILE_CELLS);
        assert!(
            (cells - budget).abs() / budget < 0.02,
            "{phone:?} holds {cells} cells against a budget of {MOBILE_CELLS}"
        );
        let ratio = phone.height as f64 / phone.width as f64;
        assert!(
            (ratio - 2400.0 / 1080.0).abs() < 0.02,
            "{phone:?} is the wrong shape"
        );
        assert_eq!(phone.width % 2, 0);
        assert_eq!(phone.height % 2, 0);

        // A tablet on its side is wider than it is tall, and a nonsense
        // screen still gives a grid the kernels can run over.
        let tablet = Grid::for_screen(2048, 1536);
        assert!(tablet.width > tablet.height);
        assert_eq!(Grid::for_screen(0, 0), Grid::for_screen(1, 1));
        assert!(Grid::for_screen(1, 100_000).width >= 2);
        assert_eq!(Grid::DESKTOP.wind(), (1500, 750));
        assert_eq!(
            Grid {
                width: 5,
                height: 3
            }
            .wind(),
            (3, 2)
        );
    }

    #[test]
    fn fire_rises_and_burns_out() {
        // Fire is lighter than air, so it climbs on the same rule that makes
        // sand fall, and a flame with air next to it goes out after a moment.
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        sim.paint_disk(CX, FLOOR - 96, 10, fire);
        assert!(snapshot(&sim).count(fire) > 0);
        run(&mut sim, 15);

        let world = snapshot(&sim);
        let top = world
            .highest(fire)
            .expect("some of the fire is still burning");
        assert!(
            top < (FLOOR - 116) as u32,
            "fire should have risen well above where it was painted, but its top is at row {top}"
        );

        run(&mut sim, 400);
        assert_eq!(snapshot(&sim).count(fire), 0, "fire should have burnt out");
    }

    #[test]
    fn water_on_fire_boils_into_steam_that_rises() {
        // The pair of rules in the plugins: fire touching water is put out,
        // and the water it touched becomes steam, which then climbs away.
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 40, 10, WATER);
        run(&mut sim, 20);
        let water_before = snapshot(&sim).count(WATER);
        sim.paint_disk(CX, FLOOR - 11, 5, fire);
        run(&mut sim, 5);

        let world = snapshot(&sim);
        let lit = world.count(fire);
        assert!(
            world.count(steam) > 0,
            "fire in a pool should have boiled some of it"
        );
        assert!(
            world.count(WATER) < water_before,
            "the steam should have come out of the water"
        );

        // The water puts out every flame it touches at once. What is left is
        // the middle of the blob, which the steam it made wraps until it
        // rises clear, and a flame in the open then burns out on a roll of
        // one in thirty a tick. So by now the fire is all but gone, and the
        // last few strays go given a little longer.
        run(&mut sim, 150);
        let world = snapshot(&sim);
        let strays = world.count(fire);
        assert!(
            strays * 10 < lit,
            "the water should have put the fire out, but {strays} of {lit} flames are left"
        );
        let top = world.highest(steam).expect("some steam is still about");
        assert!(
            top < (FLOOR - 146) as u32,
            "the steam should have risen well above the pool, but its top is at row {top}"
        );

        run(&mut sim, 300);
        assert_eq!(
            snapshot(&sim).count(fire),
            0,
            "the stray flames should have burnt out"
        );
    }

    #[test]
    fn a_plume_of_steam_drives_an_updraft() {
        // Steam warms the air: every cell of it pushes the wind field upwards
        // each tick, and the pressure solve carries that on up as a column.
        // A pool of steam is kept topped up the way a boiling pond would, and
        // the air well above it should be blowing upwards.
        let registry = with_plugins();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        for _ in 0..60 {
            sim.paint_disk(CX, FLOOR - 76, 15, steam);
            sim.step();
        }

        let field = wind(&sim);
        let lift = ((FLOOR - 196)..(FLOOR - 116))
            .map(|y| -wind_at(&field, CX as u32, y as u32)[1])
            .fold(0.0f32, f32::max);
        assert!(
            lift > 0.5,
            "the air above a plume of steam should be rising, but the most it does \
             in the eighty rows over it is {lift:.2} cells a tick"
        );
    }

    #[test]
    fn sand_falls_onto_the_ground_and_stays_there() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 436, 14, SAND);
        let painted = snapshot(&sim).count(SAND);
        assert!(painted > 0, "the brush should have put some sand down");

        run(&mut sim, 400);

        let world = snapshot(&sim);
        assert_eq!(
            world.count(SAND),
            painted,
            "sand should neither be created nor destroyed on the way down"
        );
        let top = world.highest(SAND).expect("the sand is still somewhere");
        assert!(
            top > (FLOOR - 96) as u32,
            "the sand should have fallen to the floor, but its highest grain is at row {top}"
        );
    }

    #[test]
    fn a_pile_of_sand_is_far_wider_than_the_column_that_made_it() {
        // A grain that cannot go straight down rolls off to the side instead,
        // which is what stops a pile from stacking into a tower. Poured through
        // a seven-cell-wide spout, the heap should end up many times that
        // across; anything near the width of the spout means the tumble is not
        // firing and the sand is piling straight up.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        for y in ((FLOOR - 476)..(FLOOR - 296)).step_by(6) {
            sim.paint_disk(CX, y, 3, SAND);
        }
        run(&mut sim, 500);

        let world = snapshot(&sim);
        let settled = (0..GRID_H)
            .flat_map(|y| (0..GRID_W).map(move |x| (x, y)))
            .filter(|&(x, y)| world.at(x, y) == SAND)
            .map(|(x, _)| x);
        let (left, right) = settled.fold((GRID_W, 0), |(lo, hi), x| (lo.min(x), hi.max(x)));
        assert!(
            right - left > 40,
            "the sand should have spread into a heap, but it is only {} cells wide",
            right - left
        );
    }

    #[test]
    fn water_finds_its_own_level() {
        // Water poured into one spot of a basin should end up spread far wider
        // than it was painted. Sand in the same place would not.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 296, 20, WATER);
        run(&mut sim, 500);

        let world = snapshot(&sim);
        let wet = |x: u32| (0..GRID_H).any(|y| world.at(x, y) == WATER);
        let spread = (0..GRID_W).filter(|&x| wet(x)).count();
        // A random walk got it to about two hundred columns in this time;
        // running straight until it meets something gets it well past that.
        assert!(
            spread > 350,
            "water should have levelled off across the floor, but it only covers {spread} columns"
        );
    }

    #[test]
    fn sand_piles_up_on_lava_rather_than_sinking_through_it() {
        // Quartz and basalt melt are about as dense as each other, so neither
        // displaces the other: sand poured on a lava pool heaps up on the
        // surface the way it would on the ground.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 60, 40, LAVA);
        run(&mut sim, 50);
        let surface = snapshot(&sim).highest(LAVA).unwrap();
        sim.paint_disk(CX, FLOOR - 166, 8, SAND);
        run(&mut sim, 300);

        let world = snapshot(&sim);
        let deepest = world.lowest(SAND).expect("the sand is still somewhere");
        assert!(
            deepest <= surface + 1,
            "the sand should sit on the lava, but some got down to row {deepest} in a pool whose \
             surface was row {surface}"
        );
        assert!(
            world.highest(SAND).unwrap() < surface,
            "the sand should have heaped up above the surface"
        );
    }

    #[test]
    fn lava_poured_into_water_shatters_into_black_sand_that_sinks() {
        // With the plugins in, water quenches lava to black sand rather than
        // the stone the built-in tables alone leave (tested above), and the
        // sand, being heavier than water, goes to the bottom rather than
        // hanging in the sea as stone would.
        let registry = with_plugins();
        let black = registry.find("Black Sand").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 56, 60, WATER);
        run(&mut sim, 200);
        sim.paint_disk(CX, FLOOR - 176, 10, LAVA);
        run(&mut sim, 300);

        let world = snapshot(&sim);
        let made = world.count(black);
        assert!(
            made > 50,
            "lava into water should have made black sand, not {made} cells"
        );
        let surface = world.highest(WATER).unwrap();
        let deepest = world.lowest(black).unwrap();
        assert!(
            deepest > surface + 10,
            "the black sand should have sunk, but gets no lower than row {deepest} under a \
             surface at row {surface}"
        );
    }

    #[test]
    fn sand_sinks_through_water() {
        // Sand is denser than water, so a grain dropped into a pool ends up
        // under it rather than floating.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 76, 30, WATER);
        run(&mut sim, 200);
        sim.paint_disk(CX, FLOOR - 166, 8, SAND);
        run(&mut sim, 400);

        let world = snapshot(&sim);
        let sand_top = world.highest(SAND).expect("the sand is still somewhere");
        let water_bottom = world.lowest(WATER).expect("the water is still somewhere");
        assert!(
            sand_top > world.highest(WATER).unwrap(),
            "the sand should have sunk below the water's surface"
        );
        assert!(
            water_bottom > sand_top,
            "some water should have been pushed up above the sand"
        );
    }

    #[test]
    fn water_meeting_lava_leaves_stone_behind() {
        // Both halves of the reaction are rules in the material files, and each
        // cell decides for itself, so this checks that both fired: the lava is
        // quenched and the water that quenched it is spent as well.
        //
        // Not all of the lava goes. The stone the first contact makes is solid,
        // so it seals the two apart and whatever is under the crust survives,
        // which is what a lava flow hit by rain actually does.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        let stone_before = snapshot(&sim).count(STONE);
        sim.paint_disk(CX, FLOOR - 66, 20, LAVA);
        run(&mut sim, 120);
        let lava_before = snapshot(&sim).count(LAVA);
        sim.paint_disk(CX, FLOOR - 116, 20, WATER);
        let water_before = snapshot(&sim).count(WATER);
        run(&mut sim, 200);

        let world = snapshot(&sim);
        assert!(
            world.count(STONE) > stone_before,
            "water meeting lava should have left new stone behind"
        );
        assert!(
            world.count(LAVA) < lava_before,
            "some of the lava should have been quenched"
        );
        assert!(
            world.count(WATER) < water_before,
            "the water that quenched it should have turned to stone too"
        );
    }

    #[test]
    fn lava_is_far_thicker_than_water() {
        // The same blob of each, dropped on the same floor. Water runs out
        // across it; lava is something like a hundred thousand times as
        // viscous, so it should still be heaped up in a mound a fraction of
        // the width. Both go in one world so they get the same weather.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX - 400, FLOOR - 296, 20, WATER);
        sim.paint_disk(CX + 400, FLOOR - 296, 20, LAVA);
        run(&mut sim, 500);

        let world = snapshot(&sim);
        let covers = |material: MaterialId| {
            (0..GRID_W)
                .filter(|&x| (0..GRID_H).any(|y| world.at(x, y) == material))
                .count()
        };
        let tallest = |material: MaterialId| {
            (0..GRID_W)
                .map(|x| (0..GRID_H).filter(|&y| world.at(x, y) == material).count())
                .max()
                .unwrap_or(0)
        };
        let (water, lava) = (covers(WATER), covers(LAVA));
        assert!(
            water > lava * 2,
            "water should have spread far wider than lava, but covers {water} columns to its {lava}"
        );
        let (water, lava) = (tallest(WATER), tallest(LAVA));
        assert!(
            lava > water * 2,
            "lava should still stand in a mound, but its tallest column is {lava} to water's {water}"
        );
    }

    #[test]
    fn hydrochloric_acid_sinks_through_a_pond_and_dilutes() {
        // Hydrochloric acid is heavier than water, so it goes to the bottom of
        // a pond rather than floating on it, and thins out into the water as
        // it goes rather than boiling it.
        let registry = with_plugins();
        let acid = registry.find("Hydrochloric Acid").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 30, WATER);
        run(&mut sim, 20);
        let water_before = snapshot(&sim).count(WATER);
        sim.paint_disk(CX, FLOOR - 96, 8, acid);
        let painted = snapshot(&sim).count(acid);
        run(&mut sim, 60);

        let world = snapshot(&sim);
        let surface = world.highest(WATER).expect("the pond is still there");
        let deepest = world.lowest(acid).expect("some acid is left");
        assert!(
            deepest > surface + 10,
            "the acid should have sunk into the pond, but gets no lower than row {deepest} \
             against a surface at row {surface}"
        );
        assert!(
            world.count(acid) < painted,
            "some of the acid should have thinned into the water"
        );
        assert!(
            world.count(WATER) > water_before,
            "and the pond should have grown by what it took in"
        );
    }

    #[test]
    fn hydrochloric_acid_boils_off_lava_and_crusts_it() {
        // Hydrochloric acid is mostly water, so lava does to it what it does
        // to water: it flashes to steam, and the lava it touched crusts over.
        let registry = with_plugins();
        let acid = registry.find("Hydrochloric Acid").unwrap();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 66, 20, LAVA);
        run(&mut sim, 120);
        let lava_before = snapshot(&sim).count(LAVA);
        sim.paint_disk(CX, FLOOR - 126, 10, acid);
        let painted = snapshot(&sim).count(acid);
        run(&mut sim, 100);

        let world = snapshot(&sim);
        assert!(world.count(steam) > 0, "the acid should have boiled off");
        assert!(world.count(acid) < painted, "and be spent by it");
        assert!(
            world.count(LAVA) < lava_before,
            "some of the lava should have crusted over"
        );
    }

    #[test]
    fn sulfuric_acid_sinks_through_a_pond_and_boils_it() {
        // Sulfuric acid is heavier still, so it sinks too, but it and water
        // give off so much heat where they meet that both spit away as steam.
        let registry = with_plugins();
        let acid = registry.find("Sulfuric Acid").unwrap();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 30, WATER);
        run(&mut sim, 20);
        let water_before = snapshot(&sim).count(WATER);
        sim.paint_disk(CX, FLOOR - 96, 8, acid);
        let painted = snapshot(&sim).count(acid);
        run(&mut sim, 80);

        let world = snapshot(&sim);
        let surface = world.highest(WATER).expect("the pond is still there");
        let deepest = world.lowest(acid).expect("some acid is left");
        assert!(
            deepest > surface + 10,
            "the acid should have sunk into the pond, but gets no lower than row {deepest} \
             against a surface at row {surface}"
        );
        assert!(
            world.count(steam) > 0,
            "acid in water should fizz off steam"
        );
        assert!(
            world.count(acid) < painted,
            "the acid should be spent by it"
        );
        assert!(
            world.count(WATER) < water_before,
            "and so should some of the water"
        );
    }

    #[test]
    fn sulfuric_acid_eats_stone_slower_than_hydrochloric() {
        // The same puddle of each on the same stone floor, far enough apart
        // not to meet. Hydrochloric acid digs in fast; sulfuric acid crusts
        // the rock over with gypsum and gets much less far.
        let registry = with_plugins();
        let hydrochloric = registry.find("Hydrochloric Acid").unwrap();
        let sulfuric = registry.find("Sulfuric Acid").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        sim.fill(0, FLOOR - 40, GRID_W as i32 - 1, FLOOR, STONE);
        // A wooden wall down the middle keeps the two apart. Hydrochloric
        // acid leaves wood alone, and what sulfuric acid chars stays solid.
        let wood = registry.find("Wood").unwrap();
        sim.fill(CX - 3, FLOOR - 120, CX + 3, FLOOR - 41, wood);
        let left = |world: &World| {
            (0..GRID_W / 2)
                .flat_map(|x| (0..GRID_H).map(move |y| (x, y)))
                .filter(|&(x, y)| world.at(x, y) == STONE)
                .count()
        };
        let right = |world: &World| {
            (GRID_W / 2..GRID_W)
                .flat_map(|x| (0..GRID_H).map(move |y| (x, y)))
                .filter(|&(x, y)| world.at(x, y) == STONE)
                .count()
        };
        let before = snapshot(&sim);
        let (left_before, right_before) = (left(&before), right(&before));
        sim.paint_disk(CX - 300, FLOOR - 60, 12, hydrochloric);
        sim.paint_disk(CX + 300, FLOOR - 60, 12, sulfuric);
        // Long enough for both to land and get going, not so long that the
        // hydrochloric acid has all been spent.
        run(&mut sim, 60);

        let world = snapshot(&sim);
        let by_hydrochloric = left_before - left(&world);
        let by_sulfuric = right_before - right(&world);
        assert!(by_sulfuric > 0, "sulfuric acid should still eat some stone");
        assert!(
            by_hydrochloric > by_sulfuric * 2,
            "hydrochloric acid should have eaten far more stone, but ate {by_hydrochloric} \
             cells to sulfuric's {by_sulfuric}"
        );
    }

    #[test]
    fn sulfuric_acid_chars_wood_and_leaves_it_standing() {
        // Poured over a block of wood, sulfuric acid blackens it into char,
        // which is a solid like the wood was and stays where the wood stood.
        let registry = with_plugins();
        let acid = registry.find("Sulfuric Acid").unwrap();
        let wood = registry.find("Wood").unwrap();
        let charcoal = registry.find("Char").unwrap();
        let soaked = registry.find("Soaked Char").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.fill(CX - 15, FLOOR - 36, CX + 15, FLOOR - 6, wood);
        let wood_before = snapshot(&sim).count(wood);
        sim.paint_disk(CX, FLOOR - 60, 10, acid);
        run(&mut sim, 200);

        let world = snapshot(&sim);
        let charred = world.count(charcoal) + world.count(soaked);
        assert!(charred > 0, "the acid should have charred some of the wood");
        assert!(world.count(wood) < wood_before, "and used up that wood");
        for coal in [charcoal, soaked] {
            if let Some(top) = world.highest(coal) {
                assert!(
                    top >= (FLOOR - 36) as u32,
                    "char should stay where the wood was, but some got up to row {top}"
                );
            }
        }
    }

    #[test]
    fn sulfuric_acid_chars_deeper_the_more_of_it_there_is() {
        // The acid soaks on into the wood through the char it makes, so a
        // pool blackens it well below the surface, and a splash only skins
        // it. Neither goes all the way through a thick slab. The two go on
        // either side of one slab, far enough apart not to meet.
        let registry = with_plugins();
        let acid = registry.find("Sulfuric Acid").unwrap();
        let wood = registry.find("Wood").unwrap();
        let charcoal = registry.find("Char").unwrap();
        let soaked = registry.find("Soaked Char").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        let top = FLOOR - 80;
        sim.fill(0, top, GRID_W as i32 - 1, FLOOR, wood);
        let (splash, pool) = (CX - 600, CX + 600);
        sim.paint_disk(splash, top - 20, 3, acid);
        sim.paint_disk(pool, top - 50, 30, acid);
        run(&mut sim, 1500);

        let world = snapshot(&sim);
        // How far below the slab's top the char reaches within 100 columns of
        // where the acid landed.
        let depth = |x: i32| {
            (x - 100..x + 100)
                .flat_map(|x| (top..=FLOOR).map(move |y| (x as u32, y as u32)))
                .filter(|&(x, y)| [charcoal, soaked].contains(&world.at(x, y)))
                .map(|(_, y)| y as i32 - top)
                .max()
                .unwrap_or(-1)
        };
        let (by_splash, by_pool) = (depth(splash), depth(pool));
        assert!(by_splash >= 0, "the splash should have charred the surface");
        assert!(
            by_pool > by_splash + 3,
            "a pool should char deeper than a splash, but reached {by_pool} rows to the \
             splash's {by_splash}"
        );
        assert!(
            by_pool < FLOOR - top,
            "even a pool should not char right through the slab"
        );
        assert!(
            world.count(acid) < 100,
            "the pool should have soaked away into the char, but {} cells of it are left",
            world.count(acid)
        );
    }

    #[test]
    fn hydrochloric_acid_leaves_wood_alone() {
        // Only sulfuric acid is greedy enough for water to char wood.
        let registry = with_plugins();
        let acid = registry.find("Hydrochloric Acid").unwrap();
        let wood = registry.find("Wood").unwrap();
        let charcoal = registry.find("Char").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        sim.fill(0, FLOOR - 6, GRID_W as i32 - 1, FLOOR, wood);
        let wood_before = snapshot(&sim).count(wood);
        sim.paint_disk(CX, FLOOR - 40, 10, acid);
        run(&mut sim, 200);

        let world = snapshot(&sim);
        assert_eq!(world.count(charcoal), 0);
        assert_eq!(world.count(wood), wood_before);
    }

    #[test]
    fn hydrogen_chloride_settles_slowly_onto_the_ground() {
        // The gas is heavier than air, but only just, so it sinks like a fog
        // rather than falling like sand. The same blob of each goes in at the
        // same height: by the time the sand is down, the gas should still be
        // mostly up in the air, and given long enough it should get to the
        // ground too.
        let registry = with_plugins();
        let gas = registry.find("Hydrogen Chloride").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        let start = FLOOR - 300;
        sim.paint_disk(CX - 400, start, 10, gas);
        sim.paint_disk(CX + 400, start, 10, SAND);
        let painted = snapshot(&sim).count(gas);
        let middle = |world: &World, material: MaterialId| {
            let rows: Vec<u32> = (0..GRID_H)
                .flat_map(|y| (0..GRID_W).map(move |x| (x, y)))
                .filter(|&(x, y)| world.at(x, y) == material)
                .map(|(_, y)| y)
                .collect();
            rows.iter().sum::<u32>() as i32 / rows.len().max(1) as i32
        };
        run(&mut sim, 150);

        let world = snapshot(&sim);
        let (gas_row, sand_row) = (middle(&world, gas), middle(&world, SAND));
        assert!(
            sand_row > FLOOR - 60,
            "the sand should be down by now, but is still around row {sand_row}"
        );
        assert!(
            gas_row < sand_row - 100,
            "the gas should be settling far more slowly, but is around row {gas_row} to the \
             sand's {sand_row}"
        );
        assert!(gas_row > start, "but it should be on its way down");

        run(&mut sim, 750);
        let world = snapshot(&sim);
        let lowest = world
            .lowest(gas)
            .expect("some of the gas should still be about");
        assert!(
            lowest as i32 >= FLOOR - 8,
            "the gas should have reached the ground, but gets no lower than row {lowest}"
        );
        assert!(
            world.count(gas) > painted / 4,
            "and not have all thinned away on the way"
        );
    }

    #[test]
    fn the_two_acids_give_off_hydrogen_chloride() {
        // Hydrochloric acid poured on sulfuric acid loses its gas to it. The
        // sulfuric acid sinks, so the gas comes off underneath and has to
        // bubble up through the hydrochloric acid to get out.
        let registry = with_plugins();
        let hydrochloric = registry.find("Hydrochloric Acid").unwrap();
        let sulfuric = registry.find("Sulfuric Acid").unwrap();
        let gas = registry.find("Hydrogen Chloride").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 15, sulfuric);
        run(&mut sim, 20);
        sim.paint_disk(CX, FLOOR - 60, 10, hydrochloric);
        let painted = snapshot(&sim).count(hydrochloric);
        run(&mut sim, 150);

        let world = snapshot(&sim);
        assert!(world.count(gas) > 0, "the acids should have given off gas");
        assert!(
            world.count(hydrochloric) < painted,
            "and the hydrochloric acid should be what it came out of"
        );
        let top = world.highest(gas).unwrap();
        let liquid = world.highest(hydrochloric).unwrap_or(GRID_H);
        assert!(
            top < liquid,
            "the gas should have bubbled up out of the acid, but gets no higher than row {top} \
             under acid at row {liquid}"
        );
    }

    #[test]
    fn water_soaks_up_hydrogen_chloride_into_acid() {
        // The gas settles on a pond and dissolves into it, and the water it
        // dissolves in turns to hydrochloric acid.
        let registry = with_plugins();
        let gas = registry.find("Hydrogen Chloride").unwrap();
        let acid = registry.find("Hydrochloric Acid").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 30, WATER);
        run(&mut sim, 20);
        sim.paint_disk(CX, FLOOR - 60, 15, gas);
        let painted = snapshot(&sim).count(gas);
        run(&mut sim, 300);

        let world = snapshot(&sim);
        assert!(
            world.count(acid) > 0,
            "the pond should have turned some of the gas into acid"
        );
        assert!(
            world.count(gas) < painted / 2,
            "and soaked up most of the gas doing it, but {} of {painted} cells are left",
            world.count(gas)
        );
    }

    /// The average row `material` sits at, or `None` if there is none of it.
    fn mean_row(world: &World, material: MaterialId) -> Option<u32> {
        let rows: Vec<u32> = (0..GRID_H)
            .flat_map(|y| (0..GRID_W).map(move |x| (x, y)))
            .filter(|&(x, y)| world.at(x, y) == material)
            .map(|(_, y)| y)
            .collect();
        (!rows.is_empty()).then(|| rows.iter().sum::<u32>() / rows.len() as u32)
    }

    #[test]
    fn salt_dissolves_into_salt_water_that_sinks_under_fresh() {
        // Salt dropped in a pond dissolves, and the salt water it makes is
        // heavier than the water round it, so it ends up underneath.
        let registry = with_plugins();
        let salt = registry.find("Salt").unwrap();
        let brine = registry.find("Salt Water").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 30, WATER);
        run(&mut sim, 20);
        sim.paint_disk(CX, FLOOR - 60, 6, salt);
        let painted = snapshot(&sim).count(salt);
        run(&mut sim, 300);

        let world = snapshot(&sim);
        assert!(
            world.count(salt) < painted,
            "some of the salt should dissolve"
        );
        assert!(world.count(brine) > 0, "into salt water");
        let (brine_row, water_row) = (
            mean_row(&world, brine).unwrap(),
            mean_row(&world, WATER).unwrap(),
        );
        assert!(
            brine_row > water_row + 5,
            "the salt water should lie under the fresh, but sits around row {brine_row} to \
             the water's {water_row}"
        );
    }

    #[test]
    fn salt_water_boiled_on_lava_leaves_salt_behind() {
        let registry = with_plugins();
        let salt = registry.find("Salt").unwrap();
        let brine = registry.find("Salt Water").unwrap();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 66, 20, LAVA);
        run(&mut sim, 120);
        sim.paint_disk(CX, FLOOR - 126, 10, brine);
        run(&mut sim, 100);

        let world = snapshot(&sim);
        assert!(world.count(steam) > 0, "the salt water should boil");
        assert!(world.count(salt) > 0, "and leave its salt behind");
    }

    #[test]
    fn sulfuric_acid_on_salt_gives_off_hydrogen_chloride() {
        let registry = with_plugins();
        let salt = registry.find("Salt").unwrap();
        let acid = registry.find("Sulfuric Acid").unwrap();
        let gas = registry.find("Hydrogen Chloride").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 20, 12, salt);
        run(&mut sim, 60);
        let heap = snapshot(&sim).count(salt);
        sim.paint_disk(CX, FLOOR - 70, 8, acid);
        run(&mut sim, 150);

        let world = snapshot(&sim);
        assert!(
            world.count(gas) > 0,
            "the acid should drive the gas out of the salt"
        );
        assert!(world.count(salt) < heap, "using the salt up");
        let sulfate = registry.find("Sodium Sulfate").unwrap();
        assert!(
            world.count(sulfate) > 0,
            "and leaving sodium sulfate where the acid was"
        );
    }

    #[test]
    fn salt_turns_a_flame_yellow() {
        let registry = with_plugins();
        let salt = registry.find("Salt").unwrap();
        let flame = registry.find("Sodium Flame").unwrap();
        let fire = registry.find("Fire").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 20, 12, salt);
        run(&mut sim, 60);
        sim.paint_disk(CX, FLOOR - 30, 10, fire);
        run(&mut sim, 8);

        let world = snapshot(&sim);
        assert!(
            world.count(flame) > 0,
            "fire next to the salt should have turned yellow"
        );
    }

    #[test]
    fn a_grain_of_sodium_sulfate_grows_a_needle_of_glaubers_salt() {
        // A pool of sulfate water with one small seed dropped in. The crystal
        // grows far faster upwards than sideways, so what stands on the
        // bottom afterwards should be a tall, thin needle.
        let registry = with_plugins();
        let sulfate = registry.find("Sodium Sulfate").unwrap();
        let solution = registry.find("Sulfate Water").unwrap();
        let crystal = registry.find("Glauber's Salt").unwrap();
        let tip = registry.find("Glauber's Salt Tip").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 40, solution);
        run(&mut sim, 20);
        let surface = snapshot(&sim).highest(solution).unwrap();
        sim.paint_disk(CX, FLOOR - 70, 1, sulfate);
        run(&mut sim, 400);

        let world = snapshot(&sim);
        assert!(
            world.count(crystal) > 0,
            "the seed should have grown a crystal"
        );
        // The longest unbroken run of crystal in any column, and in any row
        // below the surface, where a crust may be forming, near the seed.
        let columns = (CX - 20) as u32..(CX + 20) as u32;
        let rows = (surface + 3)..GRID_H;
        let longest = |cells: Vec<Vec<(u32, u32)>>| {
            cells
                .iter()
                .map(|line| {
                    line.iter()
                        .fold((0, 0), |(best, run), &(x, y)| {
                            let solid = [crystal, tip].contains(&world.at(x, y));
                            let run = if solid { run + 1 } else { 0 };
                            (best.max(run), run)
                        })
                        .0
                })
                .max()
                .unwrap_or(0)
        };
        let tallest = longest(
            columns
                .clone()
                .map(|x| rows.clone().map(|y| (x, y)).collect())
                .collect(),
        );
        let widest = longest(
            rows.clone()
                .map(|y| columns.clone().map(|x| (x, y)).collect())
                .collect(),
        );
        assert!(
            tallest >= 20,
            "the crystal should have grown up into a needle, but its tallest column is {tallest}"
        );
        assert!(
            widest * 2 < tallest,
            "and stayed thin, but it is {widest} wide to {tallest} tall"
        );
    }

    #[test]
    fn water_dissolves_sodium_sulfate() {
        let registry = with_plugins();
        let sulfate = registry.find("Sodium Sulfate").unwrap();
        let solution = registry.find("Sulfate Water").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 30, WATER);
        run(&mut sim, 20);
        sim.paint_disk(CX, FLOOR - 60, 6, sulfate);
        let painted = snapshot(&sim).count(sulfate);
        run(&mut sim, 200);

        let world = snapshot(&sim);
        assert!(
            world.count(sulfate) < painted,
            "some of the powder should go"
        );
        assert!(world.count(solution) > 0, "into sulfate water");
    }

    #[test]
    fn heat_turns_glaubers_salt_back_to_powder() {
        // The crystals hold water, and heat drives it out and leaves them
        // as loose sodium sulfate.
        let registry = with_plugins();
        let sulfate = registry.find("Sodium Sulfate").unwrap();
        let crystal = registry.find("Glauber's Salt").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.fill(CX - 10, FLOOR - 26, CX + 10, FLOOR - 6, crystal);
        sim.paint_disk(CX + 25, FLOOR - 20, 8, LAVA);
        run(&mut sim, 200);

        let world = snapshot(&sim);
        assert!(
            world.count(sulfate) > 0,
            "the lava should have turned some crystal to powder"
        );
    }

    #[test]
    fn a_painted_cell_starts_at_the_air_temperature_or_its_own() {
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        sim.paint_disk(CX, FLOOR - 50, 3, SAND);
        sim.fill(CX + 20, FLOOR - 50, CX + 25, FLOOR - 45, STONE);
        sim.paint_disk(CX + 40, FLOOR - 50, 3, LAVA);
        sim.paint_disk(CX + 60, FLOOR - 50, 3, fire);

        let world = snapshot(&sim);
        assert_eq!(world.degrees(100, 100), AMBIENT, "the air is at ambient");
        assert_eq!(world.degrees(CX, FLOOR - 50), AMBIENT, "and so is sand");
        assert_eq!(world.degrees(CX + 22, FLOOR - 48), AMBIENT, "and stone");
        assert_eq!(world.degrees(CX + 40, FLOOR - 50), 1100.0, "lava is molten");
        assert_eq!(world.degrees(CX + 60, FLOOR - 50), 800.0, "fire is hot");

        // A hotter world paints hotter, and clearing leaves the air at it.
        sim.set_ambient(35.0);
        sim.paint_disk(CX, FLOOR - 50, 3, SAND);
        assert_eq!(snapshot(&sim).degrees(CX, FLOOR - 50), 35.0);
        sim.clear();
        assert_eq!(snapshot(&sim).degrees(100, 100), 35.0);
        let whole = vec![SOIL; Grid::DESKTOP.cells()];
        sim.load(&whole);
        assert_eq!(snapshot(&sim).degrees(100, 100), 35.0, "and so does a load");
    }

    #[test]
    fn heat_spreads_from_lava_into_the_rock_beside_it_and_not_far() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        // A slab of stone with a pool of lava set into the top of it.
        sim.fill(CX - 100, FLOOR - 40, CX + 100, FLOOR, STONE);
        sim.fill(CX - 10, FLOOR - 40, CX + 10, FLOOR - 30, LAVA);
        run(&mut sim, 120);

        let world = snapshot(&sim);
        let beside = world.degrees(CX + 12, FLOOR - 35);
        let under = world.degrees(CX, FLOOR - 25);
        let far = world.degrees(CX + 90, FLOOR - 20);
        assert!(beside > 300.0, "the rock beside the pool is hot: {beside}");
        assert!(under > 100.0, "and so is the rock under it: {under}");
        assert!(
            far < AMBIENT + 1.0,
            "but the far end of the slab has not felt it: {far}"
        );
        let pool = world.degrees(CX, FLOOR - 35);
        assert!(pool > 1050.0, "the lava itself has hardly cooled: {pool}");
        assert_eq!(
            world.count(LAVA),
            21 * 11,
            "and none of it has set against the cold rock"
        );
        // The air over the pool is warmed, but only for a few cells.
        let over = world.degrees(CX, FLOOR - 42);
        let high = world.degrees(CX, FLOOR - 60);
        assert!(over > 100.0, "the air just over the pool is warm: {over}");
        assert!(high < AMBIENT + 5.0, "the air well above it is not: {high}");
    }

    #[test]
    fn heat_moving_through_rock_is_kept_but_for_the_slow_leak() {
        // A hot spot in a slab of stone spreads out, and the trade between
        // cells loses none of it: the only heat that goes is the little
        // every cell leaks back to the world each tick, so the sum of the
        // temperatures over the slab falls by exactly that much. This is
        // what the dithered rounding has to get right on average, in the
        // trade and in the leak both. The slab is wide enough that nothing
        // reaches its edges in the time.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        let (x0, y0, x1, y1) = (CX - 120, FLOOR - 120, CX + 120, FLOOR);
        sim.fill(x0, y0, x1, y1, STONE);
        sim.heat_disk(CX, FLOOR - 60, 12, 900.0);
        let before = snapshot(&sim);
        let centre = before.degrees(CX, FLOOR - 60);
        assert!(
            (centre - (AMBIENT + 900.0)).abs() < 1.0,
            "the tool adds its full push at the centre: {centre}"
        );
        let inner = (x0 + 20, y0 + 20, x1 - 20, y1 - 20);
        let was = before.heat_in(inner.0, inner.1, inner.2, inner.3);

        run(&mut sim, 60);
        let after = snapshot(&sim);
        let is = after.heat_in(inner.0, inner.1, inner.2, inner.3);
        // The middle of a spot this wide only starts to cool once the edge
        // has gone, so it has lost a little, not a lot.
        let spot = after.degrees(CX, FLOOR - 60);
        assert!(spot < centre - 30.0, "the spot has cooled: {spot}");
        // The rim of the spot got almost nothing from the tool, which fades
        // to nothing at its edge, and has since been warmed from inside.
        let rim = before.degrees(CX + 12, FLOOR - 60);
        let ring = after.degrees(CX + 12, FLOOR - 60);
        assert!(
            ring > rim + 30.0,
            "and the rock at the rim has warmed: {rim} then {ring}"
        );
        // What is over the world's own temperature shrinks by one part in
        // 1024 a tick, and the rest stays.
        let cells = f64::from((inner.2 - inner.0 + 1) * (inner.3 - inner.1 + 1));
        let cold = cells * f64::from(kernels::kelvin(AMBIENT));
        let kept = (1.0 - 1.0 / f64::from(1 << kernels::LEAK_SHIFT)).powi(60);
        let due = cold + (was as f64 - cold) * kept;
        assert!(
            (was as f64 - due) / was as f64 > 0.002,
            "the leak is enough for this to tell it from none: {was} then {due}"
        );
        let drift = (is as f64 - due).abs() / was as f64;
        assert!(
            drift < 0.0005,
            "the heat in the slab should be what it was less the leak: {was}, then {is} for {due}"
        );
    }

    #[test]
    fn warmed_rock_cools_back_to_the_air_in_time() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        sim.paint_disk(CX, FLOOR - 60, 6, STONE);
        sim.heat_disk(CX, FLOOR - 60, 6, 500.0);
        // And a hot spot deep in a slab, with rock on every side of it and
        // the air a long way off. Heat there used to have nowhere to go: it
        // spread thinner and wider and the slab as a whole stayed as hot as
        // it was. Now it leaks away where it lies.
        let (x0, y0, x1, y1) = (CX + 400, FLOOR - 120, CX + 640, FLOOR);
        sim.fill(x0, y0, x1, y1, STONE);
        sim.heat_disk(CX + 520, FLOOR - 60, 12, 900.0);
        let cells = f64::from((x1 - x0 + 1) * (y1 - y0 + 1));
        let cold = cells * f64::from(kernels::kelvin(AMBIENT));
        let was = snapshot(&sim).heat_in(x0, y0, x1, y1) as f64 - cold;

        run(&mut sim, 1200);
        let world = snapshot(&sim);
        let left = world.degrees(CX, FLOOR - 60);
        assert!(
            left < AMBIENT + 15.0,
            "a small hot stone in the open air cools off: {left}"
        );
        let is = world.heat_in(x0, y0, x1, y1) as f64 - cold;
        assert!(
            is < was * 0.4,
            "most of the heat buried in the slab has gone: {was} then {is}"
        );
        let spot = world.degrees(CX + 520, FLOOR - 60);
        assert!(spot < AMBIENT + 150.0, "and the spot is cooling: {spot}");
    }

    #[test]
    fn lava_sets_where_it_is_cooled_and_stays_molten_where_it_is_not() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        // Two pools set into the top of a slab of stone, far enough apart
        // that neither feels the other.
        sim.fill(CX - 300, FLOOR - 40, CX + 300, FLOOR, STONE);
        let (left, frosted) = (CX - 200, CX + 200);
        for pool in [left, frosted] {
            sim.fill(pool - 10, FLOOR - 40, pool + 10, FLOOR - 30, LAVA);
        }
        let poured = 21 * 11;
        let stone = snapshot(&sim).count(STONE);
        // Cool one the way the Frost tool does, sixty degrees a tick, for
        // two seconds.
        for _ in 0..120 {
            sim.heat_disk(frosted, FLOOR - 38, 8, -60.0);
            sim.step();
        }
        let world = snapshot(&sim);
        assert_eq!(
            near(&world, left, 20, LAVA),
            poured,
            "the pool left alone is all still molten"
        );
        let molten = near(&world, frosted, 20, LAVA);
        assert!(
            molten < poured * 3 / 4,
            "the cooled pool has begun to set: {molten} of {poured} left"
        );
        assert_eq!(
            world.count(STONE),
            stone + poured - molten,
            "and what set is stone"
        );
        // Lava holds to its heat, so the pool left alone goes on being a
        // pool however long it sits in cold rock.
        run(&mut sim, 600);
        let world = snapshot(&sim);
        assert_eq!(near(&world, left, 20, LAVA), poured);
        let pool = world.degrees(left, FLOOR - 35);
        assert!(pool > 1050.0, "and is as hot as it was: {pool}");
    }

    #[test]
    fn cold_puts_out_a_flame_and_burning_oil() {
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let oil = registry.find("Oil").unwrap();
        let burning = registry.find("Burning Oil").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        // Two flames and two little pools of burning oil, one of each under
        // the Frost tool and the other left to burn.
        let (frosted, left) = (CX - 300, CX + 300);
        for x in [frosted, left] {
            sim.paint_disk(x, FLOOR - 200, 10, fire);
            basin_at(&mut sim, x, 12, 3, burning);
        }
        for tick in 0..25 {
            // The flame rises, so the tool follows it up.
            sim.heat_disk(frosted, FLOOR - 200 - tick, 30, -60.0);
            sim.heat_disk(frosted, FLOOR - 8, 30, -60.0);
            sim.step();
        }
        let world = snapshot(&sim);
        let flames = near(&world, left, 60, fire);
        assert!(flames > 50, "the flame left alone still burns: {flames}");
        assert_eq!(near(&world, frosted, 60, fire), 0, "the cooled one is out");
        // A flame off the last of the oil can relight a cell of it for a
        // moment, so nearly none stands for none.
        let alight = near(&world, left, 60, burning);
        let cooled = near(&world, frosted, 60, burning);
        assert!(alight > 30, "the oil left alone still burns: {alight}");
        assert!(
            cooled * 10 < alight,
            "the cooled oil is out: {cooled} against {alight}"
        );
        assert!(
            near(&world, frosted, 60, oil) > 30,
            "and is oil again, not gone"
        );
    }

    #[test]
    fn water_boils_from_heat_alone() {
        let registry = with_plugins();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 40, 20, WATER);
        run(&mut sim, 20);
        assert_eq!(snapshot(&sim).count(steam), 0, "nothing boils on its own");

        sim.heat_disk(CX, FLOOR - 16, 10, 200.0);
        run(&mut sim, 5);
        let world = snapshot(&sim);
        assert!(world.count(steam) > 20, "the heated water has boiled off");
    }

    #[test]
    fn chilled_steam_condenses_and_a_hot_stone_is_quenched_by_cold() {
        let registry = with_plugins();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        // A cloud of steam in the open, well away from any ceiling it could
        // condense on, holds itself at the boil and stays steam.
        sim.paint_disk(CX, FLOOR - 200, 12, steam);
        run(&mut sim, 10);
        let before = snapshot(&sim);
        assert_eq!(before.count(WATER), 0, "steam does not rain on its own");
        let cloud = before.count(steam);
        assert!(cloud > 300, "and the cloud is still there: {cloud}");

        // Cooled hard, as the frost cools it, it rains out at once.
        let [x, y] = {
            let (mut sx, mut sy, mut n) = (0i64, 0i64, 0i64);
            for yy in 0..GRID_H {
                for xx in 0..GRID_W {
                    if before.at(xx, yy) == steam {
                        sx += i64::from(xx);
                        sy += i64::from(yy);
                        n += 1;
                    }
                }
            }
            [(sx / n) as i32, (sy / n) as i32]
        };
        sim.heat_disk(x, y, 20, -120.0);
        run(&mut sim, 2);
        let after = snapshot(&sim);
        assert!(after.count(WATER) > 50, "the chilled steam has condensed");

        // A hot stone cools under the same tool without any water.
        sim.paint_disk(CX + 300, FLOOR - 60, 5, STONE);
        sim.heat_disk(CX + 300, FLOOR - 60, 5, 500.0);
        sim.heat_disk(CX + 300, FLOOR - 60, 5, -500.0);
        let stone = snapshot(&sim).degrees(CX + 300, FLOOR - 60);
        assert!(
            (stone - AMBIENT).abs() < 1.0,
            "what the torch gave, the frost took back: {stone}"
        );
        // And nothing goes below absolute zero, however hard it is chilled.
        sim.heat_disk(CX + 300, FLOOR - 60, 5, -5000.0);
        let floor_of_cold = snapshot(&sim).degrees(CX + 300, FLOOR - 60);
        assert_eq!(floor_of_cold, -273.0);
    }

    #[test]
    fn wood_catches_from_heat_alone_and_a_crystal_melts() {
        let registry = with_plugins();
        let wood = registry.find("Wood").unwrap();
        let fire = registry.find("Fire").unwrap();
        let crystal = registry.find("Glauber's Salt").unwrap();
        let sulfate = registry.find("Sodium Sulfate").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.fill(CX - 10, FLOOR - 40, CX + 10, FLOOR - 6, wood);
        sim.fill(CX + 200, FLOOR - 26, CX + 220, FLOOR - 6, crystal);
        run(&mut sim, 100);
        let calm = snapshot(&sim);
        assert_eq!(
            calm.count(fire),
            0,
            "wood does not catch at room temperature"
        );
        assert_eq!(calm.count(sulfate), 0, "nor does the crystal come apart");

        // Well past wood's kindling point at the centre of the torch.
        sim.heat_disk(CX, FLOOR - 20, 8, 400.0);
        // And only a little, a few degrees past where the crystal melts.
        sim.heat_disk(CX + 210, FLOOR - 16, 8, 30.0);
        run(&mut sim, 40);
        let world = snapshot(&sim);
        assert!(world.count(fire) > 0, "the heated wood has caught");
        assert!(
            world.count(sulfate) > 0,
            "and the warmed crystal has melted"
        );
    }

    #[test]
    fn a_hot_grain_carries_its_heat_as_it_falls() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        // One grain, heated, dropped from a height. A lone grain gives its
        // heat up to the air around it in a second or so, since a cell of
        // air holds as much heat as a cell of sand here, but a fall of a
        // few ticks is well short of that, so it lands still hot.
        sim.paint_disk(CX, FLOOR - 36, 0, SAND);
        sim.heat_disk(CX, FLOOR - 36, 0, 800.0);
        run(&mut sim, 16);
        let world = snapshot(&sim);
        let landed = world.lowest(SAND).expect("the grain is still there");
        assert!(landed > (FLOOR - 36) as u32 + 20, "it fell");
        let x = (0..GRID_W).find(|&x| world.at(x, landed) == SAND).unwrap();
        let heat = world.degrees(x as i32, landed as i32);
        assert!(heat > 100.0, "and it is still hot where it landed: {heat}");
    }

    #[test]
    fn lava_into_salt_water_gives_off_hydrogen_chloride() {
        // Laze: the salt in the sea breaks down where lava meets it, and some
        // of it comes off as the gas. Fresh water has no chloride in it, so
        // lava into fresh water gives off none.
        let registry = with_plugins();
        let brine = registry.find("Salt Water").unwrap();
        let gas = registry.find("Hydrogen Chloride").unwrap();
        let steam = registry.find("Steam").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 50, 30, brine);
        basin_at(&mut sim, CX + 600, 50, 30, WATER);
        run(&mut sim, 20);
        sim.paint_disk(CX, FLOOR - 76, 10, LAVA);
        sim.paint_disk(CX + 600, FLOOR - 76, 10, LAVA);
        run(&mut sim, 30);

        let world = snapshot(&sim);
        let near = |x0: i32, material: MaterialId| {
            ((x0 - 100) as u32..(x0 + 100) as u32)
                .flat_map(|x| (0..GRID_H).map(move |y| (x, y)))
                .filter(|&(x, y)| world.at(x, y) == material)
                .count()
        };
        assert!(
            near(CX, steam) > 0,
            "the sea should boil where the lava hits it"
        );
        assert!(near(CX, gas) > 0, "and give off hydrogen chloride");
        assert!(near(CX + 600, steam) > 0, "fresh water should boil too");
        assert_eq!(near(CX + 600, gas), 0, "but give off none of the gas");
    }

    /// How many cells of `material` lie within `half` columns either side of
    /// `x0`, top to bottom.
    fn near(world: &World, x0: i32, half: i32, material: MaterialId) -> usize {
        ((x0 - half) as u32..=(x0 + half) as u32)
            .flat_map(|x| (0..GRID_H).map(move |y| (x, y)))
            .filter(|&(x, y)| world.at(x, y) == material)
            .count()
    }

    #[test]
    fn ice_melts_slowly_and_from_the_outside_in() {
        // Thawing ice holds itself at 0°C, soaking up the heat that comes
        // in, and only melts where it is open to the air or wet, so a block
        // in warm air takes a while and keeps a solid middle until late.
        let registry = with_plugins();
        let ice = registry.find("Ice").unwrap();
        let thawing = registry.find("Thawing Ice").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.fill(CX - 10, FLOOR - 26, CX + 10, FLOOR - 6, ice);
        let block = snapshot(&sim).count(ice);
        let solid = |world: &World| world.count(ice) + world.count(thawing);

        run(&mut sim, 60);
        let world = snapshot(&sim);
        assert!(
            solid(&world) * 10 > block * 8,
            "a second in, most of the block should still be solid: {} of {block}",
            solid(&world)
        );

        run(&mut sim, 240);
        let world = snapshot(&sim);
        assert!(
            world.count(WATER) > 0,
            "by five seconds it has started to run"
        );
        assert!(
            [ice, thawing].contains(&world.at(CX as u32, (FLOOR - 16) as u32)),
            "but the middle of the block is still solid"
        );

        run(&mut sim, 2100);
        let world = snapshot(&sim);
        assert!(
            solid(&world) * 20 < block,
            "and in the end it melts: {} of {block} left",
            solid(&world)
        );
    }

    #[test]
    fn water_freezes_under_the_frost_and_salt_melts_ice_far_below_freezing() {
        let registry = with_plugins();
        let ice = registry.find("Ice").unwrap();
        let thawing = registry.find("Thawing Ice").unwrap();
        let salt = registry.find("Salt").unwrap();
        let brine = registry.find("Salt Water").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        basin(&mut sim, 40, 10, WATER);
        sim.fill(CX + 390, FLOOR - 16, CX + 410, FLOOR - 6, ice);
        run(&mut sim, 20);
        assert_eq!(
            near(&snapshot(&sim), CX, 40, ice),
            0,
            "nothing freezes at room temperature"
        );

        for _ in 0..10 {
            sim.heat_disk(CX, FLOOR - 11, 40, -60.0);
            run(&mut sim, 1);
        }
        run(&mut sim, 30);
        let world = snapshot(&sim);
        assert!(
            near(&world, CX, 40, ice) > 100,
            "the chilled pond should have frozen"
        );

        // Salt on the slab melts it into salt water colder than the ice was.
        // It is coldest while the salt is still going in, and warms from
        // there once it has all dissolved.
        sim.paint_disk(CX + 400, FLOOR - 22, 4, salt);
        run(&mut sim, 10);
        let world = snapshot(&sim);
        let coldest = (CX + 380..=CX + 420)
            .flat_map(|x| (FLOOR - 30..FLOOR).map(move |y| (x, y)))
            .map(|(x, y)| world.degrees(x, y))
            .fold(f32::MAX, f32::min);
        assert!(
            coldest < -15.0,
            "the salt should pull the temperature well below freezing: {coldest}"
        );
        run(&mut sim, 50);
        let world = snapshot(&sim);
        assert!(
            near(&world, CX + 400, 30, brine) > 20,
            "melting the ice into salt water"
        );
        assert!(
            near(&world, CX + 400, 30, ice) + near(&world, CX + 400, 30, thawing) < 21 * 11,
            "eating into the slab"
        );
    }

    #[test]
    fn snow_keeps_in_the_cold_and_melts_in_the_warm() {
        let registry = with_plugins();
        let snow = registry.find("Snow").unwrap();
        let wet = registry.find("Wet Snow").unwrap();
        let ice = registry.find("Ice").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        let heap = |sim: &mut Simulation| {
            sim.clear();
            floor(sim, STONE);
            sim.paint_disk(CX, FLOOR - 18, 12, snow);
            snapshot(sim).count(snow)
        };

        sim.set_ambient(-10.0);
        let painted = heap(&mut sim);
        run(&mut sim, 600);
        let world = snapshot(&sim);
        // Some of the bottom of it has packed into ice, but none has gone.
        let kept = world.count(snow) + world.count(ice);
        assert!(
            kept * 10 > painted * 9,
            "a drift keeps in a cold world: {kept} of {painted}"
        );
        assert_eq!(world.count(WATER), 0, "and nothing melts");

        sim.set_ambient(20.0);
        let painted = heap(&mut sim);
        run(&mut sim, 60);
        let world = snapshot(&sim);
        assert!(
            (world.count(snow) + world.count(wet)) * 10 > painted * 8,
            "in a warm one it does not melt at once"
        );
        run(&mut sim, 1140);
        let world = snapshot(&sim);
        assert!(
            (world.count(snow) + world.count(wet)) * 2 < painted,
            "but it does melt"
        );
        assert!(world.count(WATER) > painted / 2, "into water");
    }

    #[test]
    fn dry_ice_chills_and_boils_off_into_a_gas_that_sinks_and_smothers_fire() {
        let registry = with_plugins();
        let dryice = registry.find("Dry Ice").unwrap();
        let gas = registry.find("Carbon Dioxide").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 12, 6, dryice);
        let painted = snapshot(&sim).count(dryice);
        run(&mut sim, 30);
        let world = snapshot(&sim);
        let low = world.lowest(dryice).unwrap() as i32;
        let chilled = world.degrees(CX, low);
        assert!(chilled < -70.0, "dry ice holds itself at -78°C: {chilled}");

        run(&mut sim, 300);
        let world = snapshot(&sim);
        assert!(world.count(dryice) < painted, "it boils off");
        assert!(world.count(gas) > 0, "into carbon dioxide");
        let row = mean_row(&world, gas).unwrap();
        assert!(
            row > (FLOOR - 30) as u32,
            "which sinks and lies along the ground, but sits around row {row}"
        );

        // A flame painted into a cloud of it goes out from the edge in, a
        // ring a tick, where one in the open air takes half a second or so.
        let fire = registry.find("Fire").unwrap();
        sim.clear();
        sim.fill(CX - 40, 600, CX + 40, 680, gas);
        sim.paint_disk(CX, 640, 10, fire);
        sim.paint_disk(CX + 400, 640, 10, fire);
        run(&mut sim, 15);
        let world = snapshot(&sim);
        assert!(
            near(&world, CX, 60, fire) * 4 < near(&world, CX + 400, 60, fire),
            "the gas should put the fire out: {} flames left in it to {} in the open",
            near(&world, CX, 60, fire),
            near(&world, CX + 400, 60, fire)
        );
    }

    #[test]
    fn oil_floats_and_burns_on_water_and_carbon_dioxide_smothers_it() {
        let registry = with_plugins();
        let oil = registry.find("Oil").unwrap();
        let burning = registry.find("Burning Oil").unwrap();
        let gas = registry.find("Carbon Dioxide").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        // Two pools, each water poured over oil, so the oil has to rise.
        let (left, right) = (CX - 300, CX + 300);
        for cx in [left, right] {
            basin_at(&mut sim, cx, 40, 6, oil);
            sim.fill(cx - 39, FLOOR - 24, cx + 39, FLOOR - 13, WATER);
        }
        run(&mut sim, 120);
        let world = snapshot(&sim);
        let (oil_row, water_row) = (
            mean_row(&world, oil).unwrap(),
            mean_row(&world, WATER).unwrap(),
        );
        assert!(
            oil_row + 5 < water_row,
            "the oil should float on the water, but sits around row {oil_row} to its {water_row}"
        );
        let pool = near(&world, left, 45, oil);

        // Lit as the torch would light them, by heating the surface past
        // where oil catches on its own.
        for cx in [left, right] {
            let top = (FLOOR - 40..FLOOR)
                .find(|&y| world.at(cx as u32, y as u32) == oil)
                .unwrap();
            sim.heat_disk(cx, top + 1, 5, 400.0);
        }
        run(&mut sim, 200);
        let world = snapshot(&sim);
        for cx in [left, right] {
            assert!(
                near(&world, cx, 45, burning) > 5,
                "both pools should have caught"
            );
        }

        // A blanket of carbon dioxide over the right-hand pool.
        sim.fill(right - 40, FLOOR - 60, right + 40, FLOOR - 45, gas);
        run(&mut sim, 1300);
        let world = snapshot(&sim);
        let (burnt, smothered) = (near(&world, left, 45, oil), near(&world, right, 45, oil));
        assert!(
            burnt * 2 < pool,
            "the open pool should have burnt down: {burnt} of {pool} left"
        );
        assert!(
            smothered > burnt * 2,
            "and the smothered one much less: {smothered} left to {burnt}"
        );
        assert_eq!(near(&world, right, 45, burning), 0, "and gone out");
        assert!(
            near(&world, left, 45, WATER) > 79 * 6,
            "the water under the fire should still be there"
        );
    }

    #[test]
    fn sulfur_melts_burns_and_its_gas_turns_water_to_acid() {
        let registry = with_plugins();
        let sulfur = registry.find("Sulfur").unwrap();
        let molten = registry.find("Molten Sulfur").unwrap();
        let burning = registry.find("Burning Sulfur").unwrap();
        let flame = registry.find("Sulfur Flame").unwrap();
        let dioxide = registry.find("Sulfur Dioxide").unwrap();
        let sulfurous = registry.find("Sulfurous Acid").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        // One heap to melt, one to light.
        sim.paint_disk(CX - 300, FLOOR - 16, 10, sulfur);
        sim.paint_disk(CX, FLOOR - 16, 10, sulfur);
        run(&mut sim, 60);
        let heap = near(&snapshot(&sim), CX, 20, sulfur);

        for _ in 0..3 {
            sim.heat_disk(CX - 300, FLOOR - 10, 12, 60.0);
            run(&mut sim, 1);
        }
        // The other is lit as the torch would light it, by heating the top
        // of it past where it catches.
        let world = snapshot(&sim);
        let top = (FLOOR - 40..FLOOR)
            .find(|&y| world.at(CX as u32, y as u32) == sulfur)
            .unwrap();
        sim.heat_disk(CX, top + 2, 5, 400.0);
        run(&mut sim, 30);
        let world = snapshot(&sim);
        assert!(
            near(&world, CX - 300, 30, molten) > 20,
            "the warmed heap should melt"
        );
        assert_eq!(
            near(&world, CX - 300, 30, burning),
            0,
            "but not catch, being nowhere near hot enough"
        );

        run(&mut sim, 120);
        let world = snapshot(&sim);
        assert!(
            near(&world, CX, 30, burning) + near(&world, CX, 30, flame) > 20,
            "the lit heap should be burning"
        );

        run(&mut sim, 900);
        let world = snapshot(&sim);
        // Some of the burning sulfur runs off the heap and goes out on the
        // cold floor, so a little is always left.
        assert!(
            near(&world, CX, 30, sulfur) * 2 < heap,
            "and burn most of the way through"
        );
        assert!(world.count(dioxide) > heap / 4, "into sulfur dioxide");

        // The gas settling on a pond turns it to acid.
        sim.clear();
        floor(&mut sim, STONE);
        basin(&mut sim, 40, 15, WATER);
        run(&mut sim, 20);
        sim.paint_disk(CX, FLOOR - 60, 15, dioxide);
        run(&mut sim, 400);
        assert!(
            snapshot(&sim).count(sulfurous) > 100,
            "the water should take the gas up into sulfurous acid"
        );
    }

    #[test]
    fn sand_with_sodium_melts_into_glass_on_lava_and_sets_as_it_cools() {
        let registry = with_plugins();
        let salt = registry.find("Salt").unwrap();
        let molten = registry.find("Molten Glass").unwrap();
        let glass = registry.find("Glass").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        // Two pools of lava, one with sand and salt dropped on it in pinches
        // side by side, the other with sand alone.
        let (mixed, plain) = (CX - 200, CX + 200);
        sim.paint_disk(mixed, FLOOR - 10, 14, LAVA);
        sim.paint_disk(plain, FLOOR - 10, 14, LAVA);
        run(&mut sim, 60);
        for dx in (-6..=6).step_by(2) {
            sim.paint_disk(mixed + dx, FLOOR - 40, 1, SAND);
            sim.paint_disk(mixed + dx + 1, FLOOR - 40, 1, salt);
        }
        sim.paint_disk(plain, FLOOR - 40, 4, SAND);
        run(&mut sim, 360);
        let world = snapshot(&sim);
        assert!(
            near(&world, mixed, 30, molten) > 5,
            "sand with salt in it should melt on lava"
        );
        assert_eq!(
            near(&world, plain, 30, molten),
            0,
            "sand on its own should not"
        );

        // A pour of molten glass in the open air sets as it cools.
        sim.paint_disk(CX + 600, FLOOR - 30, 8, molten);
        run(&mut sim, 500);
        let world = snapshot(&sim);
        assert!(
            near(&world, CX + 600, 40, glass) > 100,
            "it sets into glass"
        );
        assert_eq!(near(&world, CX + 600, 40, molten), 0, "all of it");
    }

    #[test]
    fn a_material_from_a_script_reaches_the_kernels_through_set_tables() {
        // A plugin material is registered after the world exists, so it only
        // gets to the GPU through `set_tables`. Acid from a script should then
        // fall like the liquid it says it is, which needs the props table
        // rewritten, and eat the stone floor, which needs the new rules bound.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        let stone_before = snapshot(&sim).count(STONE);

        let mut plugins = crate::plugins::Plugins::new();
        plugins
            .load(
                "acid.js",
                r#"
                const acid = sandy.material({
                    name: "Acid", color: [120, 230, 60], density: 120,
                    mobile: true, liquid: true, spread: 200,
                });
                sandy.rule({ actor: "Stone", trigger: acid, product: "Empty",
                             look: "around", chance: 2 });
                "#,
            )
            .unwrap();
        let acid = plugins.registry().find("Acid").unwrap();
        sim.set_tables(&plugins.registry());

        // Well above the floor, so it has to fall before anything can react.
        sim.paint_disk(CX, FLOOR - 96, 20, acid);
        let painted = snapshot(&sim).count(acid);
        assert!(painted > 0, "the brush should have put some acid down");
        run(&mut sim, 300);

        let world = snapshot(&sim);
        assert!(
            world.count(STONE) < stone_before,
            "acid should have eaten into the stone floor"
        );
        assert_eq!(
            world.count(acid),
            painted,
            "nothing in this rule consumes the acid itself"
        );
    }

    #[test]
    fn a_hillside_of_soil_holds_its_shape() {
        // Soil is a solid, so unlike sand it does not slump. This is the test
        // that would fail if the movement kernel started treating every
        // material as mobile.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        sim.paint_disk(CX, 100, 25, SOIL);
        let before = snapshot(&sim);
        run(&mut sim, 300);
        let after = snapshot(&sim);

        assert_eq!(before.count(SOIL), after.count(SOIL));
        assert_eq!(
            before.highest(SOIL),
            after.highest(SOIL),
            "a solid should not have moved at all"
        );
    }

    #[test]
    fn nothing_falls_out_of_the_world() {
        // The movement kernel shifts its block grid by a cell on alternate
        // passes, which leaves half a block hanging off each edge. Getting that
        // wrong loses cells at the borders, so fill the edges and count.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        for y in (0..GRID_H as i32).step_by(10) {
            sim.paint_disk(2, y, 4, SAND);
            sim.paint_disk(GRID_W as i32 - 3, y, 4, SAND);
        }
        for x in (0..GRID_W as i32).step_by(10) {
            sim.paint_disk(x, 2, 4, SAND);
        }
        let painted = snapshot(&sim).count(SAND);
        run(&mut sim, 300);

        let world = snapshot(&sim);
        assert_eq!(
            world.count(SAND),
            painted,
            "sand should pile up against the edges of the world, not vanish through them"
        );
    }

    #[test]
    fn a_gust_carries_falling_sand_downwind() {
        // Loose material in mid air rides the wind. Two identical worlds, one
        // with the wind tool swept through it and one left to the weather, so
        // what is being measured is the gust rather than gravity.
        let gpu = headless();

        let mut still = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut still, STONE);
        still.paint_disk(CX - 200, FLOOR - 456, 10, SAND);
        run(&mut still, 400);

        let mut blown = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut blown, STONE);
        blown.paint_disk(CX - 200, FLOOR - 456, 10, SAND);
        for _ in 0..400 {
            blown.add_wind_disk(CX, FLOOR - 296, 400, 4.0, 0.0);
            blown.step();
        }

        let settled = snapshot(&still).mean_x(SAND);
        let carried = snapshot(&blown).mean_x(SAND);
        assert!(
            carried > settled + 30.0,
            "the gust should have carried the sand well to the right, \
             but it landed at {carried:.0} against {settled:.0} with no wind"
        );
    }

    #[test]
    fn an_updraft_lifts_settled_sand_off_the_ground() {
        // Sand that has landed is not only nudged along by a gust: one blowing
        // straight up holds it against gravity and carries it, which is what
        // makes the wind tool look like anything. A heap is left to settle,
        // then a fan is held under it, and the top of the sand should end up
        // far above where it was resting.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX, FLOOR - 56, 20, SAND);
        run(&mut sim, 300);
        let before = snapshot(&sim);
        let resting = before.highest(SAND).expect("the sand is still somewhere");

        for _ in 0..40 {
            sim.add_wind_disk(CX, FLOOR - 26, 40, 0.0, -5.0);
            sim.step();
        }

        let world = snapshot(&sim);
        assert_eq!(
            world.count(SAND),
            before.count(SAND),
            "lifting sand should not lose any of it"
        );
        let lifted = world.highest(SAND).expect("the sand is still somewhere");
        assert!(
            lifted + 30 < resting,
            "the updraft should have lifted the sand well off the heap, \
             but its top is at row {lifted} against {resting} at rest"
        );
    }

    #[test]
    fn a_gust_travels_on_after_the_tool_has_stopped() {
        // The wind is a fluid, so a puff blown at one spot carries on across the
        // world under its own momentum rather than stopping at the edge of the
        // tool. A gust is blown to the right for a moment and the world is left
        // alone; some time later the air well beyond where the tool ever
        // reached should be moving, and moving to the right.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        for _ in 0..20 {
            sim.add_wind_disk(300, 250, 40, 6.0, 0.0);
            sim.step();
        }
        run(&mut sim, 60);

        // The strongest rightward wind anywhere past the tool's reach, which
        // ended at column 340, on the row the gust was blown along.
        let field = wind(&sim);
        let downwind = (400..GRID_W)
            .map(|x| wind_at(&field, x, 250)[0])
            .fold(0.0f32, f32::max);
        assert!(
            downwind > 1.0,
            "a second after the gust, the air sixty cells past the tool should still be \
             blowing on to the right, but the most it is doing is {downwind:.2} cells a tick"
        );
    }

    #[test]
    fn a_settled_heap_is_blown_downwind_by_a_gust_that_never_touches_it() {
        // The other half of the same claim, seen in the sand: the gust is
        // blown upwind of a heap that has settled, the tool never reaches the
        // heap, and the heap should still be shifted the way the wind went.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, STONE);
        sim.paint_disk(CX + 20, FLOOR - 26, 12, SAND);
        run(&mut sim, 200);
        let before = snapshot(&sim).mean_x(SAND);

        for _ in 0..30 {
            sim.add_wind_disk(CX - 100, FLOOR - 26, 40, 6.0, 0.0);
            sim.step();
        }
        run(&mut sim, 200);

        let after = snapshot(&sim).mean_x(SAND);
        assert!(
            after > before + 10.0,
            "the gust should have blown on to the heap and shifted it downwind, \
             but it sits at {after:.0} against {before:.0} before"
        );
    }

    #[test]
    fn the_wind_dies_down_on_its_own() {
        // A gust fades, so a world that was blown about a while ago is as calm
        // as one that never was. Two worlds at the same tick, so they share the
        // same prevailing breeze; one had a hard gust in its past. Sand dropped
        // into each afterwards should land in the same place.
        let gpu = headless();

        let mut still = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut still, STONE);
        run(&mut still, 1000);
        still.paint_disk(CX, FLOOR - 436, 10, SAND);
        run(&mut still, 300);

        let mut blown = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut blown, STONE);
        for _ in 0..100 {
            blown.add_wind_disk(CX, FLOOR - 246, 200, 6.0, 0.0);
            blown.step();
        }
        run(&mut blown, 900);
        blown.paint_disk(CX, FLOOR - 436, 10, SAND);
        run(&mut blown, 300);

        let calm = snapshot(&still).mean_x(SAND);
        let after = snapshot(&blown).mean_x(SAND);
        assert!(
            (after - calm).abs() < 6.0,
            "a gust blown fifteen seconds ago should have died away, but sand still \
             lands at {after:.0} against {calm:.0} in a world that was never blown"
        );
    }

    #[test]
    fn a_loaded_world_replaces_what_was_there_and_then_runs() {
        // A generated world arrives as one grid and goes in with one write.
        // Sand left hanging in the air by the generator should then fall
        // like any painted sand, which is the whole point of loading rather
        // than drawing: the world is alive the moment it is in.
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        sim.paint_disk(CX, 250, 40, LAVA);
        run(&mut sim, 5);

        let mut cells = vec![EMPTY; (GRID_W * GRID_H) as usize];
        for x in 0..GRID_W {
            cells[((GRID_H - 1) * GRID_W + x) as usize] = STONE;
        }
        let row = GRID_H - 400;
        for x in (CX as u32 - 100)..(CX as u32 + 100) {
            cells[(row * GRID_W + x) as usize] = SAND;
        }
        sim.load(&cells);

        let world = snapshot(&sim);
        assert_eq!(world.count(LAVA), 0, "the old world is gone");
        assert_eq!(world.count(STONE), GRID_W as usize);
        assert_eq!(world.count(SAND), 200);
        assert_eq!(world.highest(SAND), Some(row));

        run(&mut sim, 400);
        let world = snapshot(&sim);
        assert_eq!(world.count(SAND), 200, "loading loses nothing");
        assert!(
            world.highest(SAND).unwrap() > GRID_H - 100,
            "the loaded sand should have fallen to the floor"
        );
    }

    #[test]
    fn a_tree_catches_fire_from_a_flame_at_its_foot() {
        // Wood and leaves are the plugins' fuel: a cell of either next to
        // fire becomes fire. A trunk with a canopy is set alight at the
        // bottom, and after a while there should be a good deal less tree.
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let wood = registry.find("Wood").unwrap();
        let leaves = registry.find("Leaves").unwrap();
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        for y in (FLOOR - 96)..(FLOOR - 36) {
            sim.paint_disk(CX, y, 1, wood);
        }
        sim.paint_disk(CX, FLOOR - 106, 14, leaves);
        let before = snapshot(&sim);
        let fuel = before.count(wood) + before.count(leaves);

        for _ in 0..60 {
            sim.paint_disk(CX, FLOOR - 31, 6, fire);
            sim.step();
        }
        run(&mut sim, 600);

        let after = snapshot(&sim);
        let left = after.count(wood) + after.count(leaves);
        assert!(
            left < fuel / 2,
            "the fire should have taken most of the tree, but {left} of {fuel} cells are left"
        );
    }

    #[test]
    fn only_something_burning_gives_off_smoke() {
        // Smoke comes from fuel, not from fire itself. A flame held in the
        // open air gives off none, but held under a tree it chars some of the
        // wood and leaves into smoke, which rises past the top of the tree.
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let smoke = registry.find("Smoke").unwrap();
        let wood = registry.find("Wood").unwrap();
        let leaves = registry.find("Leaves").unwrap();
        let gpu = headless();

        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        for _ in 0..60 {
            sim.paint_disk(CX, FLOOR - 31, 6, fire);
            sim.step();
            assert_eq!(snapshot(&sim).count(smoke), 0, "fire alone made smoke");
        }

        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        floor(&mut sim, STONE);
        for y in (FLOOR - 96)..(FLOOR - 36) {
            sim.paint_disk(CX, y, 1, wood);
        }
        sim.paint_disk(CX, FLOOR - 106, 14, leaves);
        let canopy = (FLOOR - 120) as u32;

        let mut most = 0;
        let mut highest = u32::MAX;
        for tick in 0..600 {
            if tick < 60 {
                sim.paint_disk(CX, FLOOR - 31, 6, fire);
            }
            sim.step();
            if tick % 20 == 0 {
                let world = snapshot(&sim);
                most = most.max(world.count(smoke));
                if let Some(top) = world.highest(smoke) {
                    highest = highest.min(top);
                }
            }
        }
        assert!(
            most > 20,
            "a burning tree should smoke, but at most {most} cells did"
        );
        assert!(
            highest < canopy,
            "the smoke should have risen past the tree, but it only got to row {highest}"
        );
    }

    #[test]
    fn smoke_stains_the_air_it_rises_through_and_fire_does_not() {
        // Smoke is a tinting material: the air it sits in takes on its
        // colour, which the haze is then drawn in. Fire is not, so a flame
        // leaves the air as it was.
        let registry = with_plugins();
        let smoke = registry.find("Smoke").unwrap();
        let fire = registry.find("Fire").unwrap();
        let gpu = headless();
        let strongest = |sim: &Simulation| {
            sim.read_tint()
                .expect("read the tint back")
                .iter()
                .fold(0.0f32, |most, t| most.max(t[3]))
        };

        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        sim.paint_disk(CX, FLOOR - 96, 10, fire);
        run(&mut sim, 20);
        assert_eq!(strongest(&sim), 0.0, "fire stained the air");

        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);
        sim.paint_disk(CX, FLOOR - 96, 10, smoke);
        run(&mut sim, 20);
        let tint = sim.read_tint().unwrap();
        let (wind_w, _) = Grid::DESKTOP.wind();
        let at = |x: i32, y: i32| tint[(y as u32 / 2 * wind_w + x as u32 / 2) as usize];
        let middle = at(CX, FLOOR - 110);
        assert!(
            middle[3] > 0.5,
            "the smoke barely stained the air: {middle:?}"
        );
        // Premultiplied, so dividing out the strength gives smoke's colour.
        let grey = middle[0] / middle[3] * 255.0;
        assert!(
            (grey - 70.0).abs() < 4.0,
            "the stain is the wrong colour: {grey}"
        );

        sim.clear();
        assert_eq!(strongest(&sim), 0.0, "clearing should wash the stain out");
    }

    #[test]
    fn the_eraser_clears_what_the_brush_painted() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        sim.paint_disk(CX, 250, 20, STONE);
        assert!(snapshot(&sim).count(STONE) > 0);
        sim.paint_disk(CX, 250, 25, EMPTY);
        assert_eq!(snapshot(&sim).count(STONE), 0);
    }

    #[test]
    fn a_filled_rectangle_is_clipped_and_reads_back_cell_by_cell() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        // Corners in the wrong order, and hanging off the right edge.
        let right = GRID_W - 1;
        sim.fill(GRID_W as i32 + 5, 12, (right - 9) as i32, 10, STONE);
        let world = snapshot(&sim);
        assert_eq!(world.count(STONE), 10 * 3);
        assert_eq!(world.at(right - 9, 10), STONE);
        assert_eq!(world.at(right, 12), STONE);
        assert_eq!(world.at(right - 10, 11), EMPTY);
        assert_eq!(
            sim.read_cell((right - 4) as i32, 11)
                .unwrap()
                .map(|w| w & 0xff),
            Some(2)
        );
        assert_eq!(sim.read_cell(0, 0).unwrap().map(|w| w & 0xff), Some(0));
        assert_eq!(sim.read_cell(-1, 0).unwrap(), None);
        assert_eq!(sim.read_cell(0, GRID_H as i32).unwrap(), None);
        // Nothing at all is fine.
        sim.fill(-10, -10, -5, -5, SAND);
        assert_eq!(snapshot(&sim).count(SAND), 0);
        assert_eq!(sim.ticks(), 0);
        run(&mut sim, 3);
        assert_eq!(sim.ticks(), 3);
    }

    #[test]
    fn clearing_empties_the_whole_world() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        floor(&mut sim, SOIL);
        sim.paint_disk(CX, 200, 30, WATER);
        run(&mut sim, 20);
        assert!(snapshot(&sim).count(EMPTY) < (GRID_W * GRID_H) as usize);

        sim.clear();
        assert_eq!(snapshot(&sim).count(EMPTY), (GRID_W * GRID_H) as usize);
    }

    #[test]
    fn a_fill_over_some_materials_leaves_the_rest_alone() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        // Three stripes side by side, with air above them.
        sim.fill(100, 50, 109, 59, STONE);
        sim.fill(110, 50, 119, 59, SAND);
        sim.fill(120, 50, 129, 59, SOIL);
        sim.fill_over((100, 40), (129, 59), WATER, &[EMPTY, SAND], None);
        let world = snapshot(&sim);
        assert_eq!(world.count(STONE), 100, "the stone was not to be touched");
        assert_eq!(world.count(SOIL), 100, "nor the soil");
        assert_eq!(world.count(SAND), 0, "the sand was to go");
        assert_eq!(world.count(WATER), 30 * 10 + 100, "the air and the sand");
        assert_eq!(world.at(115, 55), WATER);
        assert_eq!(world.at(99, 45), EMPTY, "nothing outside the rectangle");

        // An empty list fills nothing, and a rectangle off the world is fine.
        sim.fill_over((0, 0), (50, 30), LAVA, &[], None);
        sim.fill_over((-20, -20), (-10, -10), LAVA, &[EMPTY], None);
        assert_eq!(snapshot(&sim).count(LAVA), 0);
    }

    #[test]
    fn a_fill_can_be_cut_along_a_slanting_line() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        // A square of eleven cells a side, cut corner to corner: the line
        // runs from its top left down to its bottom right.
        let corner_to_corner = |below| Cut {
            from: (200, 100),
            to: (210, 110),
            below,
        };
        let (top_left, bottom_right) = ((200, 100), (210, 110));
        let below = Some(corner_to_corner(true));
        sim.fill_over(top_left, bottom_right, SAND, &[EMPTY], below);
        let world = snapshot(&sim);
        // The diagonal and everything under it: 11 + 10 + ... + 1.
        assert_eq!(world.count(SAND), 66);
        assert_eq!(world.at(200, 100), SAND, "the line itself is filled");
        assert_eq!(world.at(210, 110), SAND);
        assert_eq!(world.at(200, 110), SAND, "and the corner below it");
        assert_eq!(world.at(210, 100), EMPTY, "but not the one above");
        assert_eq!(world.at(205, 104), EMPTY, "nor the cell just over the line");

        // The other side of the same line takes the rest, and the diagonal
        // again, which is sand by now and so is left alone.
        let above = Some(corner_to_corner(false));
        sim.fill_over(top_left, bottom_right, WATER, &[EMPTY], above);
        let world = snapshot(&sim);
        assert_eq!(world.count(WATER), 55);
        assert_eq!(world.at(210, 100), WATER);

        // The line is the same line wherever the rectangle is clipped: a
        // slope that runs off the left edge of the world carries on from
        // where it would have been. This one falls a row a column from row
        // 300 at column -5, so it is at row 305 on the edge.
        let off_the_edge = Cut {
            from: (-5, 300),
            to: (5, 310),
            below: true,
        };
        sim.fill_over((-5, 300), (5, 310), STONE, &[EMPTY], Some(off_the_edge));
        let world = snapshot(&sim);
        assert_eq!(world.at(0, 304), EMPTY);
        assert_eq!(world.at(0, 305), STONE);
        assert_eq!(world.at(5, 309), EMPTY);
        assert_eq!(world.at(5, 310), STONE);
        // Rows 305 to 310 in the first column, one fewer in each after.
        assert_eq!(world.count(STONE), 6 + 5 + 4 + 3 + 2 + 1);

        // An upright line cuts nothing off.
        let upright = Cut {
            from: (400, 0),
            to: (400, 50),
            below: true,
        };
        sim.fill_over((400, 100), (409, 109), LAVA, &[EMPTY], Some(upright));
        assert_eq!(snapshot(&sim).count(LAVA), 100);
    }

    #[test]
    fn the_survey_finds_the_ground_under_trees_and_stops_at_a_cave() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        let bottom = GRID_H as i32 - 1;
        // Flat ground a hundred deep from column 500 on, with a hill on it,
        // a post of soil standing in for a tree, a heap of sand, a slab
        // hanging in the air, and a cave under the surface.
        sim.fill(500, bottom - 99, GRID_W as i32 - 1, bottom, STONE);
        sim.fill(600, bottom - 199, 650, bottom - 100, STONE);
        sim.fill(700, bottom - 299, 702, bottom - 100, SOIL);
        sim.fill(800, bottom - 149, 820, bottom - 100, SAND);
        sim.fill(900, bottom - 400, 920, bottom - 390, STONE);
        sim.fill(1000, bottom - 60, 1010, bottom - 40, EMPTY);

        let ground = sim.read_ground(&[SOIL]).unwrap();
        assert_eq!(ground.len(), GRID_W as usize);
        let top = GRID_H - 100;
        assert_eq!(ground[0], GRID_H, "no ground at all where there is none");
        assert_eq!(ground[550], top, "the flat");
        assert_eq!(ground[625], top - 100, "the hill");
        assert_eq!(ground[701], top, "the post is looked through");
        assert_eq!(ground[810], top - 50, "a heap of sand is ground too");
        assert_eq!(ground[910], top, "a slab in the air is not on the floor");
        assert_eq!(ground[1005], GRID_H - 40, "the ground stops at the cave");

        // Asked without looking through anything, the post is ground too,
        // and asked to look through sand, the heap is not.
        let ground = sim.read_ground(&[]).unwrap();
        assert_eq!(ground[701], top - 200);
        let ground = sim.read_ground(&[SAND]).unwrap();
        assert_eq!(ground[810], top);
    }

    #[test]
    fn clearing_and_loading_each_start_a_new_epoch() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        let born = sim.epoch();
        run(&mut sim, 2);
        sim.paint_disk(CX, 100, 5, SAND);
        assert_eq!(sim.epoch(), born, "ticks and paint are the same world");
        sim.clear();
        assert_eq!(sim.epoch(), born + 1);
        sim.load(&vec![EMPTY; Grid::DESKTOP.cells()]);
        assert_eq!(sim.epoch(), born + 2);
    }

    /// A shot of soil that leaves lava at its heart and water round it, so
    /// each part of it can be told from the others and from the stone floor.
    fn shot(from: (i32, i32), to: (i32, i32)) -> Shot {
        Shot {
            from,
            to,
            head: SOIL,
            radius: 2,
            trail: EMPTY,
            blast: 12,
            core: LAVA,
            core_radius: 4,
            shell: WATER,
            push: 4.0,
        }
    }

    #[test]
    fn a_projectile_flies_through_air_and_bursts_on_what_it_hits() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        sim.fill(0, 300, GRID_W as i32 - 1, 320, STONE);
        let stone = snapshot(&sim).count(STONE);

        // With no blob there, there is nothing to fly.
        sim.shoot(&shot((CX, 100), (CX + 20, 130)));
        let world = snapshot(&sim);
        assert_eq!(world.count(SOIL), 0);
        assert_eq!(world.count(LAVA) + world.count(WATER), 0);

        // A blob of thirteen cells, and one leg through open air moves it.
        sim.paint_disk(CX, 100, 2, SOIL);
        sim.shoot(&shot((CX, 100), (CX + 20, 130)));
        let world = snapshot(&sim);
        assert_eq!(world.count(SOIL), 13, "the blob arrived whole");
        assert_eq!(world.at(CX as u32 + 20, 130), SOIL);
        assert_eq!(world.at(CX as u32, 100), EMPTY, "and left where it was");
        assert_eq!(world.count(STONE), stone);
        assert_eq!(world.count(LAVA) + world.count(WATER), 0, "no blast yet");

        // The next leg runs into the floor, a long way short of its end.
        sim.shoot(&shot((CX + 20, 130), (CX + 20, 500)));
        let world = snapshot(&sim);
        assert_eq!(world.count(SOIL), 0, "the projectile is spent");
        // It stopped in the last row of air, so the heart of the blast is
        // centred there and reaches four rows into the stone.
        let (ix, iy) = (CX as u32 + 20, 299);
        assert_eq!(world.count(LAVA), 49, "a disk four cells in radius");
        assert_eq!(world.at(ix, iy), LAVA);
        assert_eq!(world.at(ix, iy + 4), LAVA, "the heart replaces the floor");
        assert_eq!(world.at(ix, iy + 5), STONE, "and the shell does not");
        assert_eq!(world.at(ix + 8, iy - 2), WATER, "the shell fills the air");
        assert_eq!(world.at(ix, iy - 13), EMPTY, "and stops at its rim");
        assert!(world.count(STONE) < stone);

        // The air is thrown outwards: right of the blast it blows right,
        // left of it left, and over it up.
        let air = wind(&sim);
        let right = wind_at(&air, ix + 6, iy - 2);
        let left = wind_at(&air, ix - 6, iy - 2);
        let over = wind_at(&air, ix, iy - 6);
        assert!(right[0] > 1.0, "not blown right: {right:?}");
        assert!(left[0] < -1.0, "not blown left: {left:?}");
        assert!(over[1] < -1.0, "not blown up: {over:?}");

        // Asking for the rest of the flight does nothing more.
        let before = world.cells;
        sim.shoot(&shot((CX + 20, 500), (CX + 20, 900)));
        sim.shoot(&shot((CX + 20, 130), (CX + 20, 500)));
        assert!(
            snapshot(&sim).cells == before,
            "a spent shot went off again"
        );
    }

    #[test]
    fn a_projectile_passes_through_gas_and_cannot_cut_a_corner() {
        let gpu = headless();
        let registry = with_plugins();
        let fire = registry.find("Fire").unwrap();
        let mut sim = Simulation::new(gpu, &registry, Grid::DESKTOP);

        // A bank of flame is nothing to hit.
        sim.fill(CX + 5, 90, CX + 10, 110, fire);
        sim.paint_disk(CX, 100, 2, SOIL);
        sim.shoot(&shot((CX, 100), (CX + 30, 100)));
        let world = snapshot(&sim);
        assert_eq!(world.at(CX as u32 + 30, 100), SOIL, "the flame stopped it");
        assert_eq!(world.count(LAVA), 0);

        // A wall one cell thick, running down to the left across a path
        // that runs down to the right. Stepping diagonally, the centre
        // would go from one side of it to the other without ever standing
        // in a cell of it: the wall's cells are an odd number of columns
        // from the path's along every row, so the two never share one.
        sim.clear();
        for step in 0..40 {
            sim.fill(
                CX + 41 - step,
                180 + step,
                CX + 41 - step,
                180 + step,
                STONE,
            );
        }
        let world = snapshot(&sim);
        assert!(
            (0..=40u32).all(|k| world.at(CX as u32 + k, 180 + k) == EMPTY),
            "the wall is in the path itself, which is not what this is testing"
        );
        sim.paint_disk(CX, 180, 2, SOIL);
        sim.shoot(&shot((CX, 180), (CX + 40, 220)));
        let world = snapshot(&sim);
        assert_eq!(world.count(SOIL), 0, "it went through the wall");
        assert_eq!(world.count(LAVA), 49, "and did not go off on it");
    }

    #[test]
    fn a_projectile_bursts_at_the_edge_of_the_world() {
        let gpu = headless();
        let mut sim = Simulation::new(gpu, &Registry::builtin(), Grid::DESKTOP);
        let bottom = GRID_H as i32 - 1;
        sim.paint_disk(CX, bottom - 30, 2, SOIL);
        sim.shoot(&shot((CX, bottom - 30), (CX, bottom + 30)));
        let world = snapshot(&sim);
        assert_eq!(world.count(SOIL), 0);
        assert_eq!(world.at(CX as u32, bottom as u32), LAVA);
    }
}
