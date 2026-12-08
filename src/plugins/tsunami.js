// Tsunami: click, and a wall of sea breaks in from the far side of the
// world and rolls towards the spot, building and quickening as it comes.
//
// How high above the ground the click is sets how big the wave is: that
// height is its full depth, so a click up in the sky rears up a towering
// wall and one on the ground sends a modest swell. It starts at a little
// over half of that and grows as it rolls.
//
// The wave runs along the land, and the land is whatever lies there: rock,
// a dune of sand, or a sea, which it rides over the top of. It carries its
// depth of water over whatever it is crossing, floods everything below its
// waterline, and tears out the trees in its way, wood and leaves alike. A
// rise lower than the waterline it climbs over. Where the land ahead rears
// up higher than the water can reach, a hill or a wall, the wave slams into
// the face and goes back the way it came, a little shallower for the blow
// and throwing spray up off it, so the far side stays dry. It does the same
// at the edge of the world. It sloshes back and forth like that between
// whatever pens it in until it is too shallow to go on, or too old. There
// is one wave at a time: a second click starts another in place of the
// first.
//
// What it leaves behind is a flood, but a shallower one than the wave was
// deep. The wave is a crest: a steep face in front, the full depth at the
// front itself, and a long back that slopes down to the wake, which is
// about a third as deep. Behind the crest the water above that line is
// taken away again, so the sea that came in goes back out and only the
// wake stays.
//
// An event cannot look at the world as it runs, so the lie of the land is
// asked for once, at the click, with `sandy.ground`, and the wave is run
// over that. Each tick the shape of the crest is laid down where the front
// has got to, with fills that only go over air, wood and leaves, so the
// ground and anything that has landed on it since the click are left alone
// without the script knowing where they are. The back of the crest is cut
// down with fills that only go over the wave's own water. That is why the
// wave is made of a material of its own, surge, which looks and flows like
// salt water: the script can take its own water back without touching a sea
// that was there before. When the wave is over, what is left of the surge
// turns into salt water.
//
// The numbers are Sandy 2's, whose world was 500 cells by 250, except for
// the crest, which is new, and the deepest wave, which is shallower here
// because the ground takes up more of this world. Distances along the
// ground are scaled by the width of this world and heights by its height,
// so the wave takes as long to cross and stands as tall against the hills
// whatever size the world is.

const W = sandy.width;
const H = sandy.height;
const across = W / 500;
const up = H / 250;

// How fast the front moves, in cells a tick: at first, at most, and how
// much it gains each tick.
const START_SPEED = 1.5 * across;
const MAX_SPEED = 6 * across;
const ACCEL = 0.06 * across;
// The shallowest a wave can be and the deepest, in cells of water over the
// ground, and how much it gains each tick on its way to its full depth.
const MIN_HEIGHT = 9 * up;
const MAX_HEIGHT = 80 * up;
const GROWTH = 0.12 * up;
// How much of its depth it keeps each time it bounces off something.
const BOUNCE_DAMP = 0.72;
// How many ticks it lasts if nothing wears it out sooner.
const LIFETIME = 280;
// The gust that carries the water along, in cells a tick, which is as hard
// as wind blows here, and the kick upwards it gets on a bounce.
const GUST = 6;
const BOUNCE_LIFT = 6;
// The gust is at least this big, in cells, however shallow the wave, and
// never bigger than the biggest brush.
const GUST_RADIUS = 20 * up;
const MAX_GUST_RADIUS = 512;

// The shape of the crest, in depths of the wave: how far the face reaches
// ahead of the front and the back trails behind it, and how deep the wake
// it leaves is.
const FACE = 0.75;
const BACK = 2.5;
const WAKE = 0.3;

// The sea is salt.
const WATER = "Salt Water";
// What the wave floods and sweeps away. Everything else stands.
const TREES = ["Wood", "Leaves"];
const SWEPT = ["Empty", ...TREES];
// How far above the waterline the wave takes the top of a tree it has
// torn out, in cells: a little more than the tallest tree.
const TREE = 40 * up;

// The water of the wave itself, for as long as the wave lasts: salt water
// in everything but name. Nothing reacts with it, which for the few
// seconds a wave lasts does not show.
const surge = sandy.material({
    name: "Surge",
    color: [52, 116, 184],
    jitter: 16,
    density: 136,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 248,
    conduct: 160,
    hidden: true,
});

// Left to itself, surge turns into salt water in a quarter of a minute or
// so. The wave does that for all of it at once when it ends; this is for
// surge that a wave never got to end over, because this plugin was loaded
// again half way through one. It fires at any temperature a cell can be.
sandy.rule({ actor: surge, above: -273, product: WATER, chance: 900 });

// The wave in progress, if there is one, and the land it is running over:
// for each column, the row where the ground starts, as it was at the click.
let wave = null;
let ground = [];

// How high the ground stands in a column, in cells above the floor. Beyond
// either edge of the world it is a wall as high as the world.
const rise = (x) => (x < 0 || x >= W ? H : H - ground[x]);

const clamp = (v, low, high) => Math.min(Math.max(v, low), high);

// The columns from `a` to `b`, in either order, as the part of them that
// is in the world, or nothing if none of it is.
const span = (a, b) => {
    const x0 = Math.max(Math.min(a, b), 0);
    const x1 = Math.min(Math.max(a, b), W - 1);
    return x0 <= x1 ? [x0, x1] : null;
};

// The row that is `level` cells above the floor.
const row = (level) => H - level;

// Flood the columns from `a` to `b` up to `level` cells above the floor,
// or, with `slope`, up to a line that falls from `level` at column `a` to
// `slope` at column `b`. The fill runs down to the lowest ground among the
// columns and leaves the ground itself alone, so each is filled down to
// its own.
const flood = (a, b, level, slope) => {
    const columns = span(a, b);
    if (!columns) return;
    const [x0, x1] = columns;
    let floor = 0;
    for (let x = x0; x <= x1; x++) floor = Math.max(floor, ground[x]);
    if (floor <= row(level)) return;
    const options = { over: SWEPT };
    if (slope !== undefined && a !== b) {
        options.below = [[a, row(level)], [b, row(slope)]];
    }
    sandy.fill(x0, row(level), x1, floor - 1, surge, options);
};

// Take the wave's own water off the top of the columns from `a` to `b`,
// down to a line that falls from `level` cells above the floor at column
// `a` to `slope` at column `b`.
const ebb = (a, b, level, slope) => {
    const columns = span(a, b);
    if (!columns || a === b) return;
    sandy.fill(columns[0], 0, columns[1], row(slope) - 1, "Empty", {
        over: [surge],
        above: [[a, row(level)], [b, row(slope)]],
    });
};

// The wave is over: what is left of it is the flood.
const settle = () => {
    wave = null;
    sandy.fill(0, 0, W - 1, H - 1, WATER, [surge]);
};

sandy.tool({
    name: "Tsunami",
    key: "T",
    onDrag: (t) => {
        // One wave a click, however long the button is held.
        if (!t.first || t.x < 0 || t.x >= W) return;
        const { x, y } = t;
        if (wave) settle();
        // Trees do not count as ground: the wave goes through them.
        sandy.ground({ through: TREES }, (found) => {
            ground = found;
            // It breaks from the edge opposite the click and rolls towards
            // it, so it bears down on the spot that was picked.
            const fromRight = x < W / 2;
            const front = fromRight ? W - 1 : 0;
            const cap = clamp(H - y - rise(x), MIN_HEIGHT, MAX_HEIGHT);
            wave = {
                dir: fromRight ? -1 : 1,
                front,
                speed: START_SPEED,
                // It breaks at a fraction of its full depth, so it can be
                // seen to rear up as it rolls.
                height: clamp(cap * 0.6, MIN_HEIGHT, cap),
                cap,
                // The ground it is standing on: the lowest it has crossed.
                base: rise(front),
                age: 0,
            };
        });
    },
});

sandy.event({
    name: "Tsunami",
    onTick: () => {
        const w = wave;
        if (!w) return;

        // An old wave has spent itself, and subsides into its flood.
        w.age += 1;
        if (w.age > LIFETIME) {
            settle();
            return;
        }

        // It gathers depth and speed as it rolls.
        w.height = Math.min(w.height + GROWTH, w.cap);
        w.speed = Math.min(w.speed + ACCEL, MAX_SPEED);

        // The water tops out its own depth above the ground it is riding.
        // Look over the columns this tick's travel will cross for the first
        // one where the land stands as high as that: a face it cannot climb.
        const from = Math.round(w.front);
        const to = Math.round(w.front + w.speed * w.dir);
        const reach = w.base + Math.floor(w.height);
        let wall = null;
        for (let x = from + w.dir; x !== to + w.dir && x >= 0 && x < W; x += w.dir) {
            if (rise(x) >= reach) {
                wall = x;
                break;
            }
        }

        // The crest is laid down the way the wave was heading when the
        // tick began, which on a bounce is up against the hill and not
        // away from it, so that is kept from before the turn.
        const heading = w.dir;
        const bounced = wall !== null;
        if (bounced) {
            // It piles up against the face and comes back at full pelt,
            // shallower for what it lost up the slope.
            w.front = wall - w.dir;
            w.dir = -w.dir;
            w.height *= BOUNCE_DAMP;
            w.speed = MAX_SPEED;
            w.base = rise(Math.round(w.front));
        } else {
            w.front += w.speed * w.dir;
            // Going down into a hollow lowers its footing, and the flood
            // line with it. Climbing leaves it where it was, so a long
            // rise adds up to a face it will bounce off in the end.
            w.base = Math.min(w.base, rise(clamp(Math.round(w.front), 0, W - 1)));
        }

        // The edge of the world turns it round as a hill does.
        let x = Math.round(w.front);
        if (x < 0 || x >= W) {
            x = clamp(x, 0, W - 1);
            w.front = x;
            w.dir = -w.dir;
            w.height *= BOUNCE_DAMP;
            w.base = rise(x);
        }
        // Too shallow to go on: the last of it is in the flood already.
        if (w.height < MIN_HEIGHT) {
            settle();
            return;
        }

        // The front itself: the band of columns crossed this tick, as wide
        // as the tick's travel so a fast wave leaves no gaps, at the full
        // depth.
        const depth = Math.floor(w.height);
        const level = w.base + depth;
        const travel = Math.ceil(w.speed);
        flood(x, x - heading * (travel - 1), level);
        // A tree with its trunk torn out does not leave its crown hanging
        // in the air over the water: what there is of it above the
        // waterline goes too.
        const crown = span(x, x - heading * (travel - 1));
        if (crown) {
            sandy.fill(crown[0], row(level + TREE), crown[1], row(level) - 1, "Empty", TREES);
        }

        // The face ahead of it, sloping down to the ground the wave stands
        // on, and stopping short of any land that stands above the
        // waterline, so that none of it lands on the far side of a hill
        // the wave cannot cross.
        const face = Math.max(1, Math.round(depth * FACE));
        let open = 0;
        while (open < face && rise(x + heading * (open + 1)) < level) open += 1;
        if (open > 0) {
            // The slope is the whole face's, however much of it there is
            // room for, so it is worked out to where the whole would end.
            const shown = level - (depth * open) / face;
            flood(x + heading, x + heading * open, level - depth / face, shown);
        }

        // The back, sloping down to the wake, where the water above the
        // slope is taken away again. It is at least two ticks' travel
        // long, so no column is passed over between one tick and the next.
        const wake = w.base + Math.round(depth * WAKE);
        const back = Math.max(2 * travel, Math.round(depth * BACK));
        ebb(x - heading * travel, x - heading * (travel + back), level, wake);

        // A gust through the body of the wave, so the water rushes along
        // with it. On a bounce it has turned with the wave and kicks
        // upwards, which throws a sheet of spray back off the hillside.
        const radius = clamp(depth * 0.6, GUST_RADIUS, MAX_GUST_RADIUS);
        sandy.wind(x, row(w.base + depth / 2), radius, GUST * w.dir, bounced ? -BOUNCE_LIFT : 0);
    },
    // A cleared or rebuilt world has no wave in it, and the land the wave
    // was running over is gone.
    onClear: () => {
        wave = null;
        ground = [];
    },
});
