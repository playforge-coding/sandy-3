// Sulfuric acid: a heavy, oily liquid that is worse news for water and wood
// than for rock.
//
// Concentrated, it is hardly any water at all, which is why it acts so
// unlike hydrochloric acid. It is thick and nearly twice as heavy as water.
// It boils at about 337°C, not 100, so it lasts on lava and fire where water
// flashes off. It is greedy for water: poured into
// a pond it spits and boils (see steam.js), and against wood or leaves it
// pulls the water out of them and leaves black char behind (see char.js). On
// stone it is slow, because what it makes there is a crust of gypsum that
// keeps the rest of the acid off the rock.

const acid = sandy.material({
    name: "Sulfuric Acid",
    // Clear when pure, but the industrial stuff is a dark amber, and a
    // smooth one, since it is an oil.
    color: [180, 128, 32],
    jitter: 8,
    // Heavier than water and hydrochloric acid, so it sinks under both, but
    // lighter than lava, so it lies on a lava pool. Sand, heavier still,
    // sinks through it.
    density: 165,
    mobile: true,
    passable: true,
    liquid: true,
    // About 25 times as viscous as water, which on the log scale the other
    // liquids use (runniness halves for every tenfold rise) comes to 95: it
    // runs, but slowly, and stands up in a low heap before it levels.
    spread: 95,
    windborne: false,
    glow: false,
    // An oil: conducts heat, but not as well as water.
    conduct: 128,
});

// Rock next to it dissolves, but far slower than with hydrochloric acid,
// since the gypsum it makes coats the rock and gets in the way. That same
// crust wastes acid, so each cell of it eats less rock before it is spent.
for (const rock of ["Stone", "Soil"]) {
    sandy.rule({ actor: rock, trigger: acid, product: "Empty", look: "around", chance: 40 });
    sandy.rule({ actor: acid, trigger: rock, product: "Empty", look: "around", chance: 40 });
}

// Lava under it cools to a crust, more slowly than under water, since the
// acid does not flash off and shatter it. The acid fumes away on top; that
// half is in steam.js.
sandy.rule({ actor: "Lava", trigger: acid, product: "Stone", look: "ortho", chance: 4 });
