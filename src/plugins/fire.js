// Fire: a flame that rises, licks outwards, and burns out.
//
// There is nothing to burn yet, so fire is what the brush paints: a hot gas,
// lighter than air, that climbs, drifts, and goes out in about half a second.
// It warms the air above it, so a bonfire stands in its own updraft, and it
// boils water into steam (see steam.js) and is put out by it.

const fire = sandy.material({
    name: "Fire",
    color: [255, 140, 40],
    // A lot of per-cell variation, so a flame is mottled rather than flat.
    jitter: 90,
    // Lighter than air, so it rises through it on the same rule that makes
    // sand fall through it.
    density: 5,
    mobile: true,
    passable: true,
    // A gas has no level to find, but the sideways creep a liquid does once
    // it can fall no further is exactly how a flame licks outwards, since a
    // gas that is rising never can fall.
    liquid: true,
    spread: 60,
    // A gust bends it over and carries it.
    windborne: true,
    glow: true,
    // Hot: pushes the air it sits in upwards, in hundredths of a cell a tick.
    draft: 30,
    // And hot in the other sense: a flame burns at eight hundred degrees and
    // keeps itself near that, and passes the heat on readily, so whatever it
    // touches heats up fast and the air around it warms for a cell or two.
    // It is held there only loosely, so the edge of a flame is cooler than
    // its heart, and enough cold can pull it down. A flame cell on its own
    // in still air at twenty degrees settles at about 350.
    temperature: 800,
    hold: 12,
    conduct: 128,
});

// A flame cooled below 250°C goes out, which is what the Frost tool does to
// it. This goes first, so that it wins over burning on.
sandy.rule({ actor: fire, below: 250, product: "Empty" });

// A flame with air next to it burns out, one tick in thirty, so it lasts
// about half a second and a blob of it thins from the edges in.
sandy.rule({ actor: fire, trigger: "Empty", product: "Empty", look: "around", chance: 30 });

// Water puts it out on contact, and so does hydrochloric acid, which is
// mostly water. What that does to the water and the acid is in steam.js.
// Sulfuric acid is not mostly water and does not put it out.
for (const wet of ["Water", "Hydrochloric Acid"]) {
    sandy.rule({ actor: fire, trigger: wet, product: "Empty", look: "around", chance: 1 });
}
