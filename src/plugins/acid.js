// Acid: a runny, faintly glowing liquid that eats through rock.
//
// This ships built into the game, but it is an ordinary plugin: a copy of it
// dropped on the window would load the same way. A material is the same kind
// of thing as the built-in ones in Rust: a row of properties, plus a few rules
// saying what turns into what when two materials touch.

const acid = sandy.material({
    name: "Acid",
    color: [120, 230, 60],
    jitter: 20,
    // Heavier than water, the way a strong mineral acid is, so it sinks to
    // the bottom of a pond. Lighter than lava, so it sits on a lava pool, and
    // sand, being heavier still, sinks straight through it.
    density: 145,
    mobile: true,
    passable: true,
    liquid: true,
    // A little thicker than water, about twice as viscous, which on the scale
    // the built-in liquids use (runniness halves for every tenfold rise in
    // viscosity) puts it a notch under water's 255.
    spread: 207,
    windborne: false,
    glow: true,
});

// Rock next to acid dissolves, a little at a time, and the acid that did it
// is spent. Both halves are written from the cell's own point of view, the
// way every rule is: "a cell of X that can see a Y becomes Z".
for (const rock of ["Stone", "Soil"]) {
    sandy.rule({ actor: rock, trigger: acid, product: "Empty", look: "around", chance: 6 });
    sandy.rule({ actor: acid, trigger: rock, product: "Empty", look: "around", chance: 12 });
}

// Lava next to acid crusts over, as it does next to water, since acid is
// mostly water. The acid boils off; that half is in steam.js. Loaded with
// the rest of the built-in plugins, blacksand.js retunes this so that the
// quench leaves loose black sand rather than stone.
sandy.rule({ actor: "Lava", trigger: acid, product: "Stone", look: "ortho", chance: 1 });
