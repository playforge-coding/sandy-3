// Worlds: the landscapes the World picker offers.
//
// A world is a plugin like any other. It registers a name and a function,
// and when that world is picked the function is handed `w`, a blank canvas
// the size of the grid, and paints the whole landscape into it. Nothing goes
// to the GPU until the function returns, so a world can be painted a cell at
// a time without it costing anything.
//
// `w` carries the seed typed into the panel (`w.seed`) and the grid size
// (`w.width`, `w.height`), and has four methods: `w.set(x, y, material)`,
// `w.get(x, y)`, `w.fill(x0, y0, x1, y1, material)` for a rectangle with both
// corners included, and `w.disk(x, y, radius, material)`. Cells off the grid
// are ignored. The origin is the top left, so a smaller y is higher up.
//
// The four worlds here share one generator, `landscape`, that takes an
// object of knobs: where the ground sits, how hilly it is, what it is made
// of, and where the sea comes up to. `sandy.noise` gives it the shape of the
// land, and `Math.random`, which is reseeded from the world seed before every
// generation, scatters the trees, so the same seed always makes the same
// world.

// How many cells of the ground's top layer are the surface material; the
// rest is the material underneath.
const SURFACE_DEPTH = 7;

// Roughly one in this many columns of dry land grows a tree.
const TREE_RARITY = 11;

// A whole number from `low` to `high`, both included.
const randomInt = (low, high) => low + Math.floor(Math.random() * (high - low + 1));

// A tree: a wood trunk rising from the ground at `x`, capped with a round
// canopy of leaves. Leaves only go into empty cells, so the trunk stays
// visible through the middle and two trees can overlap without one eating
// the other. `surface` is the topmost ground cell of the column.
function plantTree(w, x, surface) {
    const trunk = randomInt(6, 12);
    const radius = randomInt(3, 5);
    // Not if the canopy would not fit under the top of the world.
    if (surface <= trunk + radius + 1) {
        return;
    }
    w.fill(x, surface - 1, x, surface - trunk, "Wood");
    const cy = surface - trunk - 1;
    for (let dy = -radius; dy <= radius; dy++) {
        for (let dx = -radius; dx <= radius; dx++) {
            if (dx * dx + dy * dy <= radius * radius && w.get(x + dx, cy + dy) === 0) {
                w.set(x + dx, cy + dy, "Leaves");
            }
        }
    }
}

// The average of each value and the `radius` values either side of it, with
// the ends of the list repeated to fill the window at the edges.
function blur(values, radius) {
    const last = values.length - 1;
    return values.map((_, i) => {
        let sum = 0;
        for (let j = i - radius; j <= i + radius; j++) {
            sum += values[Math.min(Math.max(j, 0), last)];
        }
        return sum / (2 * radius + 1);
    });
}

// A generator for a rolling landscape. Heights in `p` are fractions of the
// world's height, from the top, so `base: 0.5` puts the ground band halfway
// down and `seaLevel: 1` leaves the world dry. `sea` is what the water below
// that line is, fresh water unless given. `frequency` is how many hills
// fit into one world's height of ground, so that a taller world gets hills
// that are wider as well as higher and the landscape keeps its shape whatever
// size the grid is. `octaves` and `gain` (4 and 0.5 unless given) set how
// much finer detail rides on the big hills, and `smooth`, if given, is how
// many cells either side each column's height is averaged over, which rounds
// off sharp peaks and sudden drops.
function landscape(p) {
    return (w) => {
        const terrain = sandy.noise({
            seed: w.seed,
            frequency: p.frequency / w.height,
            octaves: p.octaves ?? 4,
            gain: p.gain ?? 0.5,
        });
        const base = w.height * p.base;
        const amplitude = w.height * p.amplitude;
        const sea = Math.floor(w.height * p.seaLevel);
        const seawater = p.sea ?? "Water";
        // Leave a little sky at the top and a floor at the bottom.
        const highest = 4;
        const lowest = w.height - SURFACE_DEPTH - 2;

        // The surface height of every column, from one line of noise.
        let heights = [];
        for (let x = 0; x < w.width; x++) {
            heights[x] = base - terrain.at(x, 0) * amplitude;
        }
        // Two passes of a box blur, which together weigh the middle of the
        // window most and give rounded hilltops rather than flat ones.
        if (p.smooth) {
            heights = blur(blur(heights, p.smooth), p.smooth);
        }
        const surface = heights.map((y) => Math.min(Math.max(Math.floor(y), highest), lowest));

        // The ground: a cap of the surface material over the rest, and
        // the sea in any open air that lies below the waterline.
        for (let x = 0; x < w.width; x++) {
            const top = surface[x];
            w.fill(x, top, x, top + SURFACE_DEPTH - 1, p.surface);
            w.fill(x, top + SURFACE_DEPTH, x, w.height - 1, p.subsurface);
            if (sea < top) {
                w.fill(x, sea, x, top - 1, seawater);
            }
        }

        // Trees, on dry land only, and clear of the edges so a canopy is
        // never cut off by the side of the world.
        if (p.trees) {
            for (let x = 4; x <= w.width - 5; x++) {
                if (surface[x] < sea && randomInt(1, TREE_RARITY) === 1) {
                    plantTree(w, x, surface[x]);
                }
            }
        }
    };
}

// Rolling hills of soil over stone, water pooled in the valleys, and trees.
// The hills are broad and low, with little fine detail and a smoothing pass
// on top, so the slopes stay gentle.
sandy.world({
    name: "Forest",
    generate: landscape({
        base: 0.5,
        amplitude: 0.15,
        frequency: 2,
        octaves: 3,
        gain: 0.35,
        smooth: 4,
        seaLevel: 0.55,
        surface: "Soil",
        subsurface: "Stone",
        trees: true,
    }),
});

// Near-flat grassland: dry soil with the odd tree and no water at all.
sandy.world({
    name: "Plains",
    // Open country, a little warmer than the forest.
    ambient: 24,
    generate: landscape({
        base: 0.62,
        amplitude: 0.03,
        frequency: 6,
        seaLevel: 1,
        surface: "Soil",
        subsurface: "Stone",
        trees: true,
    }),
});

// A deep, salty sea over a gently rolling bed of sand.
sandy.world({
    name: "Ocean",
    // Sea air is cool.
    ambient: 15,
    generate: landscape({
        base: 0.9,
        amplitude: 0.05,
        frequency: 6,
        seaLevel: 0.12,
        sea: "Salt Water",
        surface: "Sand",
        subsurface: "Sand",
        trees: false,
    }),
});

// Arid dunes of sand over stone, bone dry, and hot: well above where
// Glauber's salt melts, so the crystals do not keep here.
sandy.world({
    name: "Desert",
    ambient: 38,
    generate: landscape({
        base: 0.5,
        amplitude: 0.2,
        frequency: 3,
        seaLevel: 1,
        surface: "Sand",
        subsurface: "Stone",
        trees: false,
    }),
});
