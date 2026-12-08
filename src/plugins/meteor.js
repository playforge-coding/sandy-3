// Meteor: click, and a ball of molten rock comes in from the top of the
// world on a slant, trailing fire, and goes off where it lands.
//
// The meteor is not painted and does not fall the way sand does. One click
// launches it from the top row, off to whichever side has room, and from
// then on an event flies it: each tick it is moved one leg further along an
// arc that ends on the spot that was clicked. `sandy.shoot` does the moving,
// and it is the GPU that notices when the leg runs into something. Sand in
// mid air, a tree, the ground, the edge of the world: whatever is first in
// the way is where it goes off, into a heart of lava with a ball of fire
// round it and a blast of wind that throws the fire outwards. The script is
// never told that it has landed. It flies the whole arc regardless, and once
// the meteor is gone the rest of the legs do nothing.
//
// Everything is sized to the world, so a meteor on a phone's small grid is
// the same fraction of the picture as one on the desktop's.

// One at Sandy 2's 500 by 250 cells, which is where the sizes below come
// from, and six on the desktop grid.
const scale = Math.sqrt((sandy.width * sandy.height) / 125000);

// The blob that is the meteor, in cells from its centre. Never a single
// cell: see the rule below.
const HEAD = Math.max(1, Math.round(0.5 * scale));
// How far it flies in a tick, in cells.
const SPEED = 3 * scale;
// How far the blast reaches, and how much of that is the molten heart.
const BLAST = Math.round(9 * scale);
const CORE = Math.round(4 * scale);
// The wind the blast throws out, in cells a tick: as hard as wind blows.
const PUSH = 6;

const meteor = sandy.material({
    name: "Meteor",
    color: [255, 170, 60],
    jitter: 40,
    // It does not move by itself, and nothing sinks into it or pushes
    // through it: only `sandy.shoot` moves it.
    density: 250,
    mobile: false,
    passable: false,
    glow: true,
    // Summoned with the tool, never painted.
    hidden: true,
    // Hotter than lava, and it stays that hot all the way down.
    temperature: 1300,
    hold: 255,
    conduct: 128,
});

// A meteor that nothing is flying burns away, so one left hanging in the
// sky, by this plugin being loaded again half way through a flight say, does
// not hang there for good. It goes from the outside in, and one in flight is
// put down whole again every tick, so this never gets to its middle.
sandy.rule({ actor: meteor, trigger: "Empty", product: "Fire", look: "ortho", chance: 30 });

// The meteors in the air: where each is, how fast it is going, and how
// many ticks it has left to fly.
let flights = [];

sandy.tool({
    name: "Meteor",
    key: "M",
    onDrag: (t) => {
        // One meteor a click, however long the button is held.
        if (!t.first) return;
        const { width, height } = sandy;
        if (t.x < 0 || t.y < 0 || t.x >= width || t.y >= height) return;

        // From the top row, as far to the side as it has to fall, so it
        // comes in at a slant. To the side with more room, so that it
        // starts on the screen and crosses it.
        const drop = Math.max(t.y, 1);
        const x0 = t.x >= width / 2 ? Math.max(t.x - drop, 0) : Math.min(t.x + drop, width - 1);

        // The arc: it sets off straight at the target at half the speed it
        // would need to get there, and gravity makes up the rest, so it
        // steepens as it falls and still comes down on the spot.
        const dx = t.x - x0;
        const ticks = Math.max(1, Math.ceil(Math.hypot(dx, drop) / SPEED));
        sandy.paint(x0, 0, HEAD, meteor);
        flights.push({
            x: x0,
            y: 0,
            // Where the last leg left it, in whole cells, which is where
            // the next has to start.
            cx: x0,
            cy: 0,
            vx: dx / ticks,
            vy: (0.5 * drop) / ticks,
            gravity: drop / (ticks * ticks),
            // It keeps going past the target if nothing was there to hit,
            // until it is out of the world.
            left: ticks * 4,
        });
    },
});

sandy.event({
    name: "Meteor",
    onTick: () => {
        for (const m of flights) {
            m.vy += m.gravity;
            m.x += m.vx;
            m.y += m.vy;
            const to = [Math.round(m.x), Math.round(m.y)];
            sandy.shoot({
                from: [m.cx, m.cy],
                to,
                head: meteor,
                radius: HEAD,
                trail: "Fire",
                blast: BLAST,
                core: "Lava",
                coreRadius: CORE,
                shell: "Fire",
                push: PUSH,
            });
            [m.cx, m.cy] = to;
            m.left -= 1;
        }
        // The edge of the world stops a meteor as the ground does, so one
        // whose arc has left the world has gone off by now.
        const { width, height } = sandy;
        flights = flights.filter(
            (m) => m.left > 0 && m.cx >= 0 && m.cx < width && m.cy < height,
        );
    },
    // A cleared or rebuilt world has no meteors in it.
    onClear: () => {
        flights = [];
    },
});
