// Steam: what water becomes when it meets something hot.
//
// It is a tile like any other: it rises through the air, drifts, rides a
// gust, and thins away after a few seconds. What it does to the world around
// it is warm the air and mist it. A plume of it pushes upwards on the wind
// field and stands in its own updraft, which sets the air above a boiling
// pool moving and lifts loose sand it passes over, and the air it leaves
// behind is stained white, so the updraft shows as a mist.
//
// Water boils where it touches fire or lava, and so does hydrochloric acid,
// which is mostly water. The lava half retunes the built-in rule, which had
// the water turn to stone along with the lava: the lava still crusts over,
// and the water now boils off instead. Sulfuric acid fumes away too, only
// slower, and it and water spit into steam where they meet. Steam that
// gathers under a stone or soil ceiling condenses back into water and rains
// down again.

const steam = sandy.material({
    name: "Steam",
    color: [218, 224, 230],
    jitter: 24,
    // Lighter than air, so it rises; heavier than fire, so a flame rises
    // through it.
    density: 10,
    mobile: true,
    passable: true,
    // Drifts sideways a little as it climbs, the way a flame does, only less.
    liquid: true,
    spread: 24,
    windborne: true,
    glow: false,
    // Warm: pushes the air it sits in upwards, in hundredths of a cell a tick.
    draft: 50,
    // Stains the air it sits in, so the updraft over a boiling pool shows as
    // a white mist that drifts off on the wind.
    tint: true,
    // Comes off at a hundred degrees whatever made it, the acids fizzing on
    // cold rock included, and holds to that: the heat that went into
    // boiling it is in it still. So a plume stays warm as it climbs, and
    // cannot quite boil the pool it drifts over.
    temperature: 100,
    hold: 48,
    conduct: 64,
});

// Water boils at a hundred degrees, however it got there: over lava, next
// to a flame, under the torch, or warmed through from a hot rock beside it.
sandy.rule({ actor: "Water", above: 100, product: steam, chance: 1 });

// It also boils on contact with fire, and with lava, which loads before
// this and had a rule of its own for the pair. The heat does the same job
// a tick later, but these keep the quench instant, the way it has always
// been, and catch the corner a flame only touches diagonally.
sandy.rule({ actor: "Water", trigger: "Fire", product: steam, look: "around", chance: 1 });
sandy.rule({ actor: "Water", trigger: "Lava", product: steam, look: "ortho", chance: 1 });

// Hydrochloric acid is mostly water and boils a little above it; sulfuric
// acid boils at about 337 degrees.
sandy.rule({ actor: "Hydrochloric Acid", above: 108, product: steam, chance: 1 });
sandy.rule({ actor: "Sulfuric Acid", above: 337, product: steam, chance: 10 });

// Hydrochloric acid is mostly water, so it boils on lava and fire just the
// same.
for (const hot of ["Lava", "Fire"]) {
    sandy.rule({ actor: "Hydrochloric Acid", trigger: hot, product: steam, look: "around", chance: 1 });
}

// Hydrochloric acid eating rock fizzes as it goes, so the acid a reaction
// uses up goes off as a puff of vapour rather than just vanishing. This
// replaces the rule in hydrochloric.js that left nothing behind.
for (const rock of ["Stone", "Soil"]) {
    sandy.rule({ actor: "Hydrochloric Acid", trigger: rock, product: steam, look: "around", chance: 12 });
}

// Sulfuric acid boils far hotter than water, so it lasts a while on lava
// before it fumes off, and longer next to a flame, which is cooler. The
// fumes are white, much like steam, and go the same way.
sandy.rule({ actor: "Sulfuric Acid", trigger: "Lava", product: steam, look: "around", chance: 10 });
sandy.rule({ actor: "Sulfuric Acid", trigger: "Fire", product: steam, look: "around", chance: 40 });

// Sulfuric acid and water that meet give off a great deal of heat, enough
// that the two spit and fizz away as steam, a little at a time, until one of
// them is spent. So the acid dropped in a pond sinks through it bubbling,
// and a pond poured on the acid boils off the top of it.
sandy.rule({ actor: "Sulfuric Acid", trigger: "Water", product: steam, look: "ortho", chance: 20 });
sandy.rule({ actor: "Water", trigger: "Sulfuric Acid", product: steam, look: "ortho", chance: 20 });

// Thins away into the air over a few seconds.
sandy.rule({ actor: steam, trigger: "Empty", product: "Empty", look: "around", chance: 300 });

// Condenses on a cold ceiling and falls back as water.
for (const rock of ["Stone", "Soil"]) {
    sandy.rule({ actor: steam, trigger: rock, product: "Water", look: "above", chance: 40 });
}

// And condenses wherever it is chilled well below the boil, which the air
// never manages on its own, since the steam holds to a hundred, but the
// frost does: a plume under it rains out.
sandy.rule({ actor: steam, below: 60, product: "Water", chance: 1 });
