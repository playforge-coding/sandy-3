// Sulfur: a yellow powder that melts, burns blue, and makes rain acid.
//
// Sulfur melts at a low 115°C into a runny orange liquid, so the torch or a
// warm rock turns a heap of it into a pool, which sets back into powder as
// it cools. At about 232°C it catches, from a flame or on its own, and burns
// as a dark red pool under a dim blue flame.
//
// It burns the way oil does (see oil.js): only where it is open to the air,
// through a material of its own kept out of the picker, burning sulfur,
// which stays in the pool, hot, and gives off blue flames from the top until
// it is used up. The flame is a second hidden material that only sulfur
// makes. The heat of the burning lights the sulfur beside it, so a heap
// melts and burns on down through itself once it is lit. Water puts it out,
// and so does carbon dioxide.
//
// What it burns into is sulfur dioxide, a choking gas about twice as heavy
// as air, which sinks and pools like hydrogen chloride does. Water takes it
// up into sulfurous acid, a weak acid, which is how burning sulfur in coal
// makes acid rain. The acid eats slowly at stone and soil, the way acid rain
// wears away a statue, and boiled, gives its gas back up.

const sulfur = sandy.material({
    name: "Sulfur",
    color: [232, 210, 64],
    jitter: 20,
    // About as heavy as salt.
    density: 170,
    mobile: true,
    passable: true,
    liquid: false,
    windborne: true,
    // A poor conductor, so a heap melts from wherever the heat is.
    conduct: 24,
});

const molten = sandy.material({
    name: "Molten Sulfur",
    color: [222, 138, 34],
    jitter: 14,
    // A little lighter than the solid, about as heavy as sulfuric acid.
    density: 164,
    mobile: true,
    passable: true,
    liquid: true,
    // Just melted, it is about ten times as thick as water.
    spread: 128,
    windborne: false,
    // Painted just above its melting point, and melted sulfur starts there.
    temperature: 120,
    // Better than the powder, which is full of air, and the pool stirs.
    conduct: 64,
});

const burning = sandy.material({
    name: "Burning Sulfur",
    // Burning sulfur goes a deep blood red.
    color: [168, 40, 28],
    jitter: 30,
    density: 164,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 128,
    windborne: false,
    glow: true,
    hidden: true,
    // Held hot while it burns, well past where sulfur catches, so it keeps
    // lighting the sulfur beside it. Not pinned, so the Frost tool can cool
    // it until it goes out.
    temperature: 450,
    hold: 24,
    conduct: 64,
});

const flame = sandy.material({
    name: "Sulfur Flame",
    color: [70, 110, 255],
    // Fire's movement, so it rises and licks about as a flame does.
    jitter: 70,
    density: 5,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 60,
    windborne: true,
    glow: true,
    draft: 20,
    hidden: true,
    // Cooler than a wood fire, and held there loosely, the way fire is.
    temperature: 600,
    hold: 12,
    conduct: 128,
});

const dioxide = sandy.material({
    name: "Sulfur Dioxide",
    // A faint yellow haze.
    color: [222, 222, 190],
    jitter: 20,
    // A bit over twice as heavy as air, so it sinks faster than hydrogen
    // chloride and carbon dioxide do, though still slowly.
    density: 34,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 40,
    windborne: true,
    tint: true,
});

const sulfurous = sandy.material({
    name: "Sulfurous Acid",
    // Water with a sickly green to it.
    color: [116, 160, 150],
    jitter: 16,
    // A touch heavier than water, so it sinks under fresh water and lies on
    // salt water.
    density: 132,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 250,
    windborne: false,
    conduct: 160,
});

// Water puts burning sulfur and its flame out, and so does anything that is
// mostly water, and carbon dioxide smothers both. These go first, so they
// win over burning on.
const wets = ["Water", "Hydrochloric Acid", "Salt Water", "Sulfate Water", sulfurous, "Carbon Dioxide"];
for (const wet of wets) {
    sandy.rule({ actor: burning, trigger: wet, product: molten, look: "around", chance: 1 });
    sandy.rule({ actor: flame, trigger: wet, product: "Empty", look: "around", chance: 1 });
}

// Cold puts both out as well, which is what the Frost tool does. Burning
// sulfur cooled below 200°C, under the 232°C it catches at, stops burning
// and is left molten, to set as it cools further, and the flame goes out
// and leaves its gas. The flame's mark is lower since it burns cooler than
// fire and its edge in still air is already under 300°C.
sandy.rule({ actor: burning, below: 200, product: molten });
sandy.rule({ actor: flame, below: 150, product: dioxide });

// Burning sulfur burns away into flame where it meets the air, and goes out
// where it no longer does.
sandy.rule({ actor: burning, trigger: "Empty", product: flame, look: "around", chance: 60 });
sandy.rule({ actor: burning, below: 3000, product: molten, chance: 120 });

// The flame burns out in the open air, as fire does, and what it leaves is
// the gas.
sandy.rule({ actor: flame, trigger: "Empty", product: dioxide, look: "around", chance: 30 });

// Sulfur catches from a flame or lava against it, and on its own at about
// 232°C, melted or not, but only where it is open to the air. These go
// before melting, so that sulfur hot enough to burn burns.
for (const fuel of [sulfur, molten]) {
    for (const hot of ["Fire", "Lava", "Sodium Flame", flame]) {
        sandy.rule({ actor: fuel, trigger: hot, product: burning, look: "around", chance: 3 });
    }
    sandy.rule({ actor: fuel, trigger: "Empty", above: 232, product: burning, look: "around", chance: 2 });
}
// A heap of the powder has air all through it, so it catches from burning
// sulfur against it even where it is not at the surface.
sandy.rule({ actor: sulfur, trigger: burning, product: burning, look: "around", chance: 30 });

// It melts at 115°C and sets again just under that.
sandy.rule({ actor: sulfur, above: 115, product: molten, chance: 2 });
sandy.rule({ actor: molten, below: 110, product: sulfur, chance: 2 });

// Water soaks the gas up and becomes sulfurous acid.
sandy.rule({ actor: "Water", trigger: dioxide, product: sulfurous, look: "around", chance: 20 });
sandy.rule({ actor: dioxide, trigger: "Water", product: "Empty", look: "around", chance: 20 });

// The gas thins away into the air slowly, as hydrogen chloride does.
sandy.rule({ actor: dioxide, trigger: "Empty", product: "Empty", look: "around", chance: 1500 });

// The acid eats stone and soil, slowly, and is used up doing it.
for (const rock of ["Stone", "Soil"]) {
    sandy.rule({ actor: rock, trigger: sulfurous, product: "Empty", look: "around", chance: 300 });
    sandy.rule({ actor: sulfurous, trigger: rock, product: "Water", look: "around", chance: 300 });
}

// Heated, the gas comes back out of it and the rest boils off as steam. The
// two rules look different ways only so that one does not replace the other
// (see salt.js).
sandy.rule({ actor: sulfurous, above: 100, product: dioxide, look: "ortho", chance: 3 });
sandy.rule({ actor: sulfurous, above: 100, product: "Steam", look: "around", chance: 1 });

// Otherwise it is water to the rest of the world: it quenches lava, puts
// out fire, and freezes.
sandy.rule({ actor: "Lava", trigger: sulfurous, product: "Black Sand", look: "ortho", chance: 1 });
for (const hot of ["Fire", "Sodium Flame"]) {
    sandy.rule({ actor: hot, trigger: sulfurous, product: "Empty", look: "around", chance: 1 });
}
sandy.rule({ actor: sulfurous, below: 0, product: "Ice", chance: 8 });
