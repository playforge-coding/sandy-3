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

// How tall a tree's trunk is, as a fraction of the world's height. Trees are
// sized from the world like the hills are, so they keep their proportions on
// a phone's smaller grid.
const TRUNK_HEIGHT = [0.055, 0.085];

// A whole number from `low` to `high`, both included.
const randomInt = (low, high) => low + Math.floor(Math.random() * (high - low + 1));

// Any number from `low` up to `high`.
const random = (low, high) => low + Math.random() * (high - low);

// A tree growing from the ground at column `x`, planned but not yet painted.
// `surface` is the list of each column's topmost ground cell. What comes
// back is the disks of its canopy, `leaves`, and a function, `wood`, that
// paints its trunk and branches. They are kept apart because the leaves go
// on before the ground and the wood after it: that way a canopy hanging over
// a slope never buries the soil, and no tree's leaves can cover up another
// tree's trunk. `null` if the tree would not fit under the top of the world.
function planTree(w, x, surface) {
    const ground = surface[x];
    const height = Math.round(w.height * random(TRUNK_HEIGHT[0], TRUNK_HEIGHT[1]));
    // Thick at the foot and about half that at the top.
    const foot = Math.max(1.5, height * random(0.06, 0.08));
    const crown = Math.max(1, height * 0.36);
    if (ground - height - 2 * crown < 4) {
        return null;
    }

    // Where the middle of the trunk is, `t` of the way up: a gentle lean
    // that grows toward the top, so the trunk curves rather than tilts.
    const lean = height * random(-0.08, 0.08);
    const middle = (t) => x + lean * t * t;
    const halfWidth = (t) => (foot * (1 - 0.5 * t)) / 2;

    const leaves = [];
    // A clump of foliage around a point: a few overlapping disks, spread
    // wider than they are tall, which reads as a mass of leaves where a
    // single circle would look like a lollipop.
    const clump = (cx, cy, size) => {
        const disks = randomInt(4, 6);
        for (let i = 0; i < disks; i++) {
            const angle = random(0, 2 * Math.PI);
            const reach = random(0.2, 0.6) * size;
            leaves.push([
                Math.round(cx + Math.cos(angle) * reach * 1.4),
                Math.round(cy + Math.sin(angle) * reach * 0.7),
                Math.round(size * random(0.45, 0.7)),
            ]);
        }
    };

    // Three or four branches from the upper part of the trunk, alternating
    // sides, each angled up and out and tipped with a clump.
    const branches = [];
    const count = randomInt(3, 4);
    let side = Math.random() < 0.5 ? -1 : 1;
    for (let i = 0; i < count; i++) {
        const t = random(0.4, 0.75);
        const angle = random(0.45, 0.9);
        const length = height * random(0.25, 0.4);
        const x0 = middle(t);
        const y0 = ground - t * height;
        const x1 = x0 + side * Math.cos(angle) * length;
        const y1 = y0 - Math.sin(angle) * length;
        branches.push([x0, y0, x1, y1, Math.max(1, halfWidth(t) * 0.6)]);
        clump(x1, y1, crown * random(0.6, 0.85));
        side = -side;
    }
    // And the crown itself, over the top of the trunk.
    clump(middle(1), ground - height - crown * 0.3, crown);

    // The ground's top cell under column `cx`, for columns off the grid too.
    const groundAt = (cx) => surface[Math.min(Math.max(cx, 0), w.width - 1)];
    // Wood goes only into the air above the ground, so a trunk on a slope
    // never cuts a notch into the hillside on its uphill side.
    const set = (cx, cy) => {
        if (cy < groundAt(cx)) {
            w.set(cx, cy, "Wood");
        }
    };

    const wood = () => {
        // The trunk, a row at a time. The bottom row reaches down to the
        // ground under each of its columns, so it stands on a slope rather
        // than hanging off the downhill side.
        for (let dy = 0; dy < height; dy++) {
            const t = dy / height;
            const y = ground - 1 - dy;
            const left = Math.round(middle(t) - halfWidth(t));
            const right = Math.round(middle(t) + halfWidth(t));
            for (let cx = left; cx <= right; cx++) {
                const bottom = dy === 0 ? Math.max(y, groundAt(cx) - 1) : y;
                for (let cy = y; cy <= bottom; cy++) {
                    set(cx, cy);
                }
            }
        }
        // The branches, as a line of small disks a cell apart.
        for (const [x0, y0, x1, y1, r] of branches) {
            const steps = Math.ceil(Math.hypot(x1 - x0, y1 - y0));
            for (let s = 0; s <= steps; s++) {
                const f = s / steps;
                const radius = Math.round(r * (1 - 0.5 * f));
                const bx = Math.round(x0 + (x1 - x0) * f);
                const by = Math.round(y0 + (y1 - y0) * f);
                for (let dy = -radius; dy <= radius; dy++) {
                    for (let dx = -radius; dx <= radius; dx++) {
                        if (dx * dx + dy * dy <= radius * radius) {
                            set(bx + dx, by + dy);
                        }
                    }
                }
            }
        }
    };

    return { leaves, wood };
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
// off sharp peaks and sudden drops. `trees`, if given, is the nearest and
// farthest two trees stand apart, as fractions of the world's height.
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

        // Trees, on dry land only, and clear of the edges so a canopy is
        // never cut off by the side of the world. Each is a random distance
        // from the last, between the two fractions of the world's height in
        // `p.trees`, so they neither line up nor pile into one long hedge.
        const trees = [];
        if (p.trees) {
            const [near, far] = p.trees.map((f) => Math.max(2, Math.round(f * w.height)));
            const margin = Math.round(w.height * TRUNK_HEIGHT[1] * 0.6);
            let x = margin + randomInt(0, far);
            while (x < w.width - margin) {
                if (surface[x] < sea) {
                    const tree = planTree(w, x, surface);
                    if (tree) {
                        trees.push(tree);
                    }
                    x += randomInt(near, far);
                } else {
                    // Under water: walk on until the shore.
                    x += 1;
                }
            }
        }
        for (const tree of trees) {
            for (const [x, y, radius] of tree.leaves) {
                w.disk(x, y, radius, "Leaves");
            }
        }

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

        for (const tree of trees) {
            tree.wood();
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
        trees: [0.045, 0.1],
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
        trees: [0.12, 0.35],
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
