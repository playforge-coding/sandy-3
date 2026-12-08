// Gamma Ray: click, and a beam comes straight down out of the sky on that
// column and takes out everything under it, all the way to the floor.
//
// Nothing stops it. Stone goes the same as sand and water: the beam leaves
// a clean shaft of empty air as wide as itself from the top of the world to
// the bottom. Its leading edge is a band of fire, and behind that it leaves
// a thread of fire down the middle of the shaft and a thin lining of it on
// the walls, which lights whatever will burn there. All of that burns out
// in half a second. Where the beam meets the floor of the world it leaves
// a scar of lava. Then the sides of the shaft do what they will: sand
// pours in, water runs down, and a lake it went through drains into
// whatever is below.
//
// Only the column matters, not how high up the click was. Each click is a
// beam of its own, so a few in a row come down side by side.
//
// The beam is as wide as Sandy 2's was against the width of its world, and
// as fast against the height, so it takes the same quarter of a second or
// so to reach the floor whatever size the world is.

const across = sandy.width / 500;
const up = sandy.height / 250;

// How far the front moves in a tick, in cells.
const SPEED = Math.max(1, Math.round(18 * up));
// How far the beam reaches to either side of its column.
const RADIUS = Math.max(1, Math.round(7 * across));
// How deep the band of fire at the front is. Behind it the beam leaves a
// thread of fire down the middle of the shaft, which reaches this far to
// either side, and a lining on each wall this many cells thick.
const TIP = Math.max(1, Math.round(5 * up));
const CORE = Math.floor(RADIUS / 5);
const LINING = Math.max(1, Math.round(RADIUS / 10));
// How deep the lava it leaves on the floor is.
const SCAR = Math.max(1, Math.round(3 * up));

// The beams on their way down: the column each is on, and the row its
// front has reached.
let beams = [];

sandy.tool({
    name: "Gamma Ray",
    key: "Y",
    onDrag: (t) => {
        // One beam a click, however long the button is held.
        if (!t.first || t.x < 0 || t.x >= sandy.width) return;
        beams.push({ x: t.x, front: 0 });
    },
});

sandy.event({
    name: "Gamma Ray",
    onTick: () => {
        const floor = sandy.height;
        for (const beam of beams) {
            const left = beam.x - RADIUS;
            const right = beam.x + RADIUS;
            const top = beam.front;
            const bottom = Math.min(top + SPEED, floor);
            // Everything the front passes this tick is gone, whatever it
            // was, and so is the glowing front the last tick left behind.
            const from = Math.max(top - TIP, 0);
            sandy.fill(left, from, right, bottom - 1, "Empty");
            // What stays behind the front is a thread of fire down the
            // middle and a lining of it on either wall, so the beam shows
            // as one line from the sky to its front and whatever will burn
            // in the walls is lit.
            sandy.fill(beam.x - CORE, from, beam.x + CORE, bottom - 1, "Fire");
            sandy.fill(left, from, left + LINING - 1, bottom - 1, "Fire");
            sandy.fill(right - LINING + 1, from, right, bottom - 1, "Fire");
            // And the last few rows are the front itself.
            sandy.fill(left, Math.max(bottom - TIP, top), right, bottom - 1, "Fire");
            beam.front = bottom;
            if (bottom >= floor) {
                sandy.fill(left, floor - SCAR, right, floor - 1, "Lava");
            }
        }
        beams = beams.filter((beam) => beam.front < floor);
    },
    // A cleared or rebuilt world has no beams in it.
    onClear: () => {
        beams = [];
    },
});
