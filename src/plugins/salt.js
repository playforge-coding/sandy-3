// Salt, the salt water it makes, and the yellow it turns a flame.
//
// Salt is a white powder, a little lighter than sand. Water dissolves it into
// salt water, which is heavier than fresh water, so it sinks and lies under
// it in a layer the way the sea does under a river mouth. Water that has
// already taken up its salt takes no more, so a heap of salt in a small pool
// stops dissolving once the pool is full. Boiled off by fire or lava, salt
// water leaves its salt behind as a crust; the steam it gives off is fresh
// and rains down as fresh water. Where lava runs into the sea, some of the
// salt breaks down in the heat and steam and comes off as hydrogen chloride,
// as it does where lava flows meet the sea in Hawaii. The plume there is
// called laze, and the rain under it is acid.
//
// Concentrated sulfuric acid on salt is the textbook way to make hydrogen
// chloride: the acid swaps itself in for the chlorine, which comes off as
// the gas. Hydrochloric acid does nothing to it.
//
// Salt in a flame burns it yellow, the deep yellow of a sodium street lamp.
// That is its own material, sodium flame, which never shows in the picker.
// It is fire in everything but its colour: it rises, lights wood, boils
// water and goes out in it, and burns out in the open air.

const salt = sandy.material({
    name: "Salt",
    color: [236, 234, 228],
    jitter: 18,
    // Lighter than sand, but heavier than water and both acids, so it sinks
    // through all of them; lava is heavier, so it lies on a lava pool.
    density: 172,
    mobile: true,
    passable: true,
    liquid: false,
    // Fine grains, like sand, so a gust lifts them.
    windborne: true,
});

const brine = sandy.material({
    name: "Salt Water",
    // A touch greener and duller than fresh water, so the two can be told
    // apart where they lie in layers.
    color: [52, 116, 184],
    jitter: 16,
    // A little heavier than fresh water, so it sinks under it, and lighter
    // than either acid.
    density: 136,
    mobile: true,
    passable: true,
    liquid: true,
    // Barely thicker than water: a notch under its 255 on the log scale.
    spread: 248,
    windborne: false,
    // Conducts as water does.
    conduct: 160,
});

const flame = sandy.material({
    name: "Sodium Flame",
    color: [255, 204, 40],
    // The rest is fire's, so it moves just as a flame does, and is as hot.
    jitter: 90,
    density: 5,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 60,
    windborne: true,
    glow: true,
    draft: 30,
    hidden: true,
    temperature: 800,
    hold: 12,
    conduct: 128,
});

// Cooled far enough it goes out, as fire does (see fire.js).
sandy.rule({ actor: flame, below: 250, product: "Empty" });

// Water dissolves salt. Each grain takes a few cells of water to dissolve,
// as real salt does, so the water is quicker to turn than the salt is to go.
sandy.rule({ actor: "Water", trigger: salt, product: brine, look: "ortho", chance: 4 });
sandy.rule({ actor: salt, trigger: "Water", product: "Empty", look: "ortho", chance: 10 });

// Sulfuric acid drives hydrogen chloride out of it, and is used up doing so.
// Loaded with the rest of the built-in plugins, sulfate.js retunes this so
// that the acid leaves sodium sulfate behind rather than nothing.
sandy.rule({ actor: salt, trigger: "Sulfuric Acid", product: "Hydrogen Chloride", look: "around", chance: 6 });
sandy.rule({ actor: "Sulfuric Acid", trigger: salt, product: "Empty", look: "around", chance: 8 });

// A flame next to salt turns yellow, and the salt slowly goes up in it. Only
// ordinary fire takes the salt: salt does not burn, so if the yellow flame it
// makes could take it too, a heap of it would burn itself away.
sandy.rule({ actor: "Fire", trigger: salt, product: flame, look: "around", chance: 2 });
sandy.rule({ actor: salt, trigger: "Fire", product: flame, look: "around", chance: 40 });

// Sodium flame burns out in the open air the way fire does.
sandy.rule({ actor: flame, trigger: "Empty", product: "Empty", look: "around", chance: 30 });

// Salt water does what water does, as far as anything else is concerned,
// with the salt left over wherever it boils. Where it boils against the heat
// some of it leaves a grain of salt and the rest goes off as steam, about
// one to three, which is close to how much salt water can hold.
//
// Where lava comes down on top of it, about one in ten goes off as
// hydrogen chloride instead. That is the sea's surface where a flow runs in,
// which is where the gas comes from in real life too. It looks only above,
// since a second rule for the same pair looking the same way would replace
// the salt one below, and goes first so that it takes its share. The gas
// settles back onto the sea and dissolves, which makes a little acid that
// thins out again (see hydrogenchloride.js and below), so a plume of it
// rains acid on the water round a lava flow without the sea turning to acid.
sandy.rule({ actor: brine, trigger: "Lava", product: "Hydrogen Chloride", look: "above", chance: 10 });
for (const hot of ["Lava", "Fire", flame]) {
    sandy.rule({ actor: brine, trigger: hot, product: salt, look: "ortho", chance: 3 });
    sandy.rule({ actor: brine, trigger: hot, product: "Steam", look: "around", chance: 1 });
}
// And it boils the same way from heat alone, at a hundred degrees. The two
// rules look different ways only so that they are two rules rather than one
// replacing the other; a rule with no trigger does not look at all.
sandy.rule({ actor: brine, above: 100, product: salt, look: "ortho", chance: 3 });
sandy.rule({ actor: brine, above: 100, product: "Steam", look: "around", chance: 1 });
sandy.rule({ actor: "Lava", trigger: brine, product: "Black Sand", look: "ortho", chance: 1 });
sandy.rule({ actor: "Fire", trigger: brine, product: "Empty", look: "around", chance: 1 });
sandy.rule({ actor: brine, trigger: "Sulfuric Acid", product: "Steam", look: "ortho", chance: 20 });
sandy.rule({ actor: "Sulfuric Acid", trigger: brine, product: "Steam", look: "ortho", chance: 20 });
sandy.rule({ actor: "Hydrochloric Acid", trigger: brine, product: brine, look: "ortho", chance: 60 });
sandy.rule({ actor: brine, trigger: "Hydrogen Chloride", product: "Hydrochloric Acid", look: "around", chance: 20 });
sandy.rule({ actor: "Hydrogen Chloride", trigger: brine, product: "Empty", look: "around", chance: 20 });

// And sodium flame does what fire does to everything else. The chances are
// the ones the fire rules use, in fire.js, steam.js, wood.js and char.js.
for (const wet of ["Water", "Hydrochloric Acid", brine]) {
    sandy.rule({ actor: flame, trigger: wet, product: "Empty", look: "around", chance: 1 });
}
sandy.rule({ actor: "Water", trigger: flame, product: "Steam", look: "around", chance: 1 });
sandy.rule({ actor: "Hydrochloric Acid", trigger: flame, product: "Steam", look: "around", chance: 1 });
sandy.rule({ actor: "Sulfuric Acid", trigger: flame, product: "Steam", look: "around", chance: 40 });
sandy.rule({ actor: "Wood", trigger: flame, product: "Fire", look: "around", chance: 12 });
sandy.rule({ actor: "Leaves", trigger: flame, product: "Fire", look: "around", chance: 3 });
for (const coal of ["Char", "Soaked Char"]) {
    sandy.rule({ actor: coal, trigger: flame, product: "Fire", look: "around", chance: 24 });
}
