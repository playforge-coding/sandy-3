// Char: what wood and leaves become where sulfuric acid gets into them.
//
// Wood is mostly cellulose, which is carbon with the makings of water bound
// up in it. Sulfuric acid is so greedy for water that it pulls those out and
// leaves the carbon behind, black and brittle, so a tree the acid runs down
// blackens from the outside in and keeps its shape. The heat that gives off
// boils the water away, and the acid at the surface goes with it, as a puff
// of steam.
//
// The acid does not stop at the surface. It soaks into the grain, and on
// through the char it has already made, which is porous, so the black works
// inwards for as long as there is acid to feed it. That takes a second
// material, soaked char: char that still has acid in it. It looks the same,
// and never shows in the picker. Each cell of it now and then soaks a
// neighbour, wood or char, and now and then dries out into plain char. It
// dries a good deal faster than it spreads, so each soaking dies out a few
// cells in, and only a pool of acid lying on the char, soaking into it the
// whole time, drives the black deep. A splash leaves a skin; a pool eats a
// trunk.
//
// What is left is charcoal, so it still burns, but more slowly than wood,
// and since what smokes in a fire is the stuff the acid already drove off,
// it burns clean, with no smoke.

const charcoal = sandy.material({
    name: "Char",
    color: [36, 32, 30],
    jitter: 18,
    // A solid, like the wood it was: a charred trunk stays standing.
    density: 255,
    mobile: false,
    passable: false,
    // As poor a conductor as the wood it was.
    conduct: 16,
});

const soaked = sandy.material({
    name: "Soaked Char",
    color: [36, 32, 30],
    jitter: 18,
    density: 255,
    mobile: false,
    passable: false,
    hidden: true,
    conduct: 16,
});

// Both kinds catch from fire and lava, at half the rate wood does, and from
// heat alone a little above where wood does. These go first so that fire
// wins over anything else a cell is doing.
for (const coal of [charcoal, soaked]) {
    for (const hot of ["Fire", "Lava"]) {
        sandy.rule({ actor: coal, trigger: hot, product: "Fire", look: "around", chance: 24 });
    }
    sandy.rule({ actor: coal, above: 350, product: "Fire", chance: 24 });
}

// Acid against wood chars it, the outside at once. Wood takes a while to
// char through, and leaves, being thin, go in a moment. The acid that does
// it is spent.
const fuels = [
    { name: "Wood", chance: 10 },
    { name: "Leaves", chance: 3 },
];
for (const fuel of fuels) {
    sandy.rule({ actor: fuel.name, trigger: "Sulfuric Acid", product: soaked, look: "around", chance: fuel.chance });
    sandy.rule({ actor: "Sulfuric Acid", trigger: fuel.name, product: "Steam", look: "around", chance: 30 });
}

// Acid lying on char soaks into it and is gone from the pool.
sandy.rule({ actor: charcoal, trigger: "Sulfuric Acid", product: soaked, look: "around", chance: 20 });
sandy.rule({ actor: "Sulfuric Acid", trigger: charcoal, product: "Empty", look: "around", chance: 40 });

// The acid in soaked char wicks into the wood and char beside it, and the
// cell it left dries out. It runs down more readily than sideways or up,
// since its weight is behind it. Drying is still quicker than either, which
// keeps a soaking from running on through a whole tree.
for (const next of ["Wood", "Leaves", charcoal]) {
    sandy.rule({ actor: next, trigger: soaked, product: soaked, look: "above", chance: 12 });
    sandy.rule({ actor: next, trigger: soaked, product: soaked, look: "ortho", chance: 60 });
}
for (const next of ["Wood", "Leaves", charcoal, "Empty", "Stone", "Soil"]) {
    sandy.rule({ actor: soaked, trigger: next, product: charcoal, look: "around", chance: 10 });
}
