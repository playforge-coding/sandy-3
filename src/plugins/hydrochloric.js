// Hydrochloric acid: a runny, faintly glowing liquid that eats through rock.
//
// Concentrated, the kind sold as muriatic acid for etching concrete: about a
// third hydrogen chloride and the rest water. That water is most of how it
// behaves. It boils off on lava and fire and quenches lava the way water
// does, and it just thins out in a pond rather than reacting with it. What
// sets it apart is how fast it eats stone and soil, and that it is used up
// doing so.
//
// This ships built into the game, but it is an ordinary plugin: a copy of it
// dropped on the window would load the same way. A material is the same kind
// of thing as the built-in ones in Rust: a row of properties, plus a few rules
// saying what turns into what when two materials touch.

const acid = sandy.material({
    name: "Hydrochloric Acid",
    // Real hydrochloric acid is clear, or a little yellow from the iron in
    // it. The green glow is there so it reads as acid at a glance.
    color: [170, 230, 70],
    jitter: 20,
    // About a fifth heavier than water, so it sinks to the bottom of a pond.
    // Lighter than sulfuric acid, so it floats on that, and lighter than
    // lava, so it sits on a lava pool. Sand, being heavier still, sinks
    // straight through it.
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
    // Mostly water, so it conducts heat as water does.
    conduct: 160,
});

// Rock next to acid dissolves, a little at a time, and the acid that did it
// is spent. Both halves are written from the cell's own point of view, the
// way every rule is: "a cell of X that can see a Y becomes Z". The acid half
// gives off a fizz of gas rather than vanishing; that is in steam.js.
for (const rock of ["Stone", "Soil"]) {
    sandy.rule({ actor: rock, trigger: acid, product: "Empty", look: "around", chance: 6 });
    sandy.rule({ actor: acid, trigger: rock, product: "Empty", look: "around", chance: 12 });
}

// Mixing it with water gives off a little heat, nowhere near enough to boil
// anything, so in a pond it just dilutes, a cell at a time, into more water.
// Slowly enough that a splash of it still sinks to the bottom first.
sandy.rule({ actor: acid, trigger: "Water", product: "Water", look: "ortho", chance: 60 });

// Lava next to acid crusts over, as it does next to water, since acid is
// mostly water. The acid boils off; that half is in steam.js. Loaded with
// the rest of the built-in plugins, blacksand.js retunes this so that the
// quench leaves loose black sand rather than stone.
sandy.rule({ actor: "Lava", trigger: acid, product: "Stone", look: "ortho", chance: 1 });
