// Sodium sulfate, the water it dissolves into, and the crystals that grow
// out of that water.
//
// Sulfuric acid driving hydrogen chloride out of salt (see salt.js) leaves
// the sodium behind with the acid. Done hot with plenty of salt, the way the
// old chemical works did it, what is left is sodium sulfate, a white powder
// they called salt cake. Cold, it stops halfway, at sodium bisulfate; here it
// always goes all the way.
//
// Water dissolves the powder into sulfate water, and out of that grows
// Glauber's salt: clear crystals, long and prism-shaped, that come out of
// the water and take some of it into themselves as they do. A grain dropped
// into a pool settles on the bottom and a needle grows up off it. Only the
// tip of a needle grows quickly; that takes a second material, the growing
// tip, which looks just like the crystal and never shows in the picker. The
// water above a tip joins on and becomes the new tip, and the old one is
// left behind as plain crystal, so the tip climbs. Now and then a tip starts
// another beside it, so a needle grows into a sheaf. Everywhere else the
// water joins on only slowly, which thickens a needle a little without it
// spreading into a block. A pool left open to the air also slowly crusts
// over at the surface as it dries.
//
// In real life Glauber's salt is mostly grown by cooling a hot solution, and
// it melts back into its own water at 32°C. Here a crystal starts from a
// grain or at the surface, and comes apart at that temperature: warm it a
// little, with the torch or the sun of a hot world, and it falls to powder.

const sulfate = sandy.material({
    name: "Sodium Sulfate",
    // Chalky, a little cooler than salt, and finer, so flatter.
    color: [226, 230, 236],
    jitter: 10,
    // About as dense as sand, so it sinks through water and the acids.
    density: 178,
    mobile: true,
    passable: true,
    liquid: false,
    windborne: true,
});

const solution = sandy.material({
    name: "Sulfate Water",
    // Paler than water, from the sulfate clouding it.
    color: [104, 152, 212],
    jitter: 16,
    // Heavier than water and salt water, so it lies under both, and lighter
    // than either acid.
    density: 140,
    mobile: true,
    passable: true,
    liquid: true,
    // A touch thicker than salt water.
    spread: 240,
    windborne: false,
});

const crystal = sandy.material({
    name: "Glauber's Salt",
    // Clear and glassy, so nearly white with a little blue, and plenty of
    // jitter so the facets glint.
    color: [210, 230, 240],
    jitter: 34,
    density: 255,
    mobile: false,
    passable: false,
});

const tip = sandy.material({
    name: "Glauber's Salt Tip",
    color: [210, 230, 240],
    jitter: 34,
    density: 255,
    mobile: false,
    passable: false,
    hidden: true,
});

// What sulfuric acid leaves of salt, where salt.js had it leave nothing.
sandy.rule({ actor: "Sulfuric Acid", trigger: "Salt", product: sulfate, look: "around", chance: 8 });

// Water dissolves the powder, a few cells of water to a grain, as it does
// salt.
sandy.rule({ actor: "Water", trigger: sulfate, product: solution, look: "ortho", chance: 4 });
sandy.rule({ actor: sulfate, trigger: "Water", product: "Empty", look: "ortho", chance: 10 });

// A needle starts in the water just above a grain of the powder. Seldom
// enough that a grain still falling through the pool is past before it
// does, so needles start on the bottom, where a grain stays put.
sandy.rule({ actor: solution, trigger: sulfate, product: tip, look: "below", chance: 200 });
// The grain under it joins the crystal.
sandy.rule({ actor: sulfate, trigger: tip, product: crystal, look: "above", chance: 10 });

// The tip climbs: the water over it becomes the tip, and the old tip, with
// a tip above it, becomes plain crystal. Now and then the water beside a
// tip becomes a tip too, and a second needle grows up alongside.
sandy.rule({ actor: solution, trigger: tip, product: tip, look: "below", chance: 6 });
sandy.rule({ actor: solution, trigger: tip, product: tip, look: "ortho", chance: 200 });
sandy.rule({ actor: tip, trigger: tip, product: crystal, look: "above", chance: 1 });

// Anywhere else the water joins on slowly, which fattens a needle a little.
for (const solid of [crystal, tip]) {
    sandy.rule({ actor: solution, trigger: solid, product: crystal, look: "ortho", chance: 400 });
}

// Open to the air, the water at the surface very slowly dries into a crust,
// which then spreads along the surface as the rest of it joins on.
sandy.rule({ actor: solution, trigger: "Empty", product: crystal, look: "above", chance: 20000 });

// Heat drives the water out of the crystals, and they fall to powder: at
// once against a flame or lava, and from thirty-two degrees on their own,
// which is the real melting point.
for (const solid of [crystal, tip]) {
    for (const hot of ["Fire", "Lava", "Sodium Flame"]) {
        sandy.rule({ actor: solid, trigger: hot, product: sulfate, look: "around", chance: 10 });
    }
    sandy.rule({ actor: solid, above: 32, product: sulfate, chance: 10 });
}

// Sodium of any kind turns a flame yellow, as salt does.
sandy.rule({ actor: "Fire", trigger: sulfate, product: "Sodium Flame", look: "around", chance: 2 });

// Otherwise sulfate water does what water does, as salt water does, and
// leaves its sulfate behind where it boils, whether against something hot
// or from heat alone (see salt.js for why the two look different ways).
sandy.rule({ actor: solution, above: 100, product: sulfate, look: "ortho", chance: 3 });
sandy.rule({ actor: solution, above: 100, product: "Steam", look: "around", chance: 1 });
for (const hot of ["Lava", "Fire", "Sodium Flame"]) {
    sandy.rule({ actor: solution, trigger: hot, product: sulfate, look: "ortho", chance: 3 });
    sandy.rule({ actor: solution, trigger: hot, product: "Steam", look: "around", chance: 1 });
}
sandy.rule({ actor: "Lava", trigger: solution, product: "Black Sand", look: "ortho", chance: 1 });
for (const flame of ["Fire", "Sodium Flame"]) {
    sandy.rule({ actor: flame, trigger: solution, product: "Empty", look: "around", chance: 1 });
}
sandy.rule({ actor: solution, trigger: "Sulfuric Acid", product: "Steam", look: "ortho", chance: 20 });
sandy.rule({ actor: "Sulfuric Acid", trigger: solution, product: "Steam", look: "ortho", chance: 20 });
sandy.rule({ actor: "Hydrochloric Acid", trigger: solution, product: solution, look: "ortho", chance: 60 });
sandy.rule({ actor: solution, trigger: "Hydrogen Chloride", product: "Hydrochloric Acid", look: "around", chance: 20 });
sandy.rule({ actor: "Hydrogen Chloride", trigger: solution, product: "Empty", look: "around", chance: 20 });
