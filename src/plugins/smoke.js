// Smoke: what's left of something that burnt.
//
// A rule only ever changes the cell it belongs to, so a burning log can't
// give off smoke while it stays a log. Instead, some of the fuel turns
// straight into smoke rather than fire. Heat from above chars a cell of wood
// or leaves into smoke, and heat from any other side sets it alight as
// before. Lava pressed right up against it scorches it to smoke too, and lava
// that is only near it sets it alight. Fire on its own has nothing to burn,
// so a flame painted in the open air, or a pool of lava, gives off no smoke.
//
// Smoke is a gas like steam, only lazier. It is heavier than steam and fire,
// so both climb through it. It is barely warm, so it rides the updraft a fire
// makes more than it makes its own. It lasts a good while longer than steam,
// and since it never condenses, it collects under a ceiling and fills a cave.

const smoke = sandy.material({
    name: "Smoke",
    color: [70, 68, 66],
    // Very blotchy, so a cloud of it reads as billows rather than a flat blob.
    jitter: 40,
    // Lighter than air, so it rises, but heavier than steam and fire.
    density: 12,
    mobile: true,
    passable: true,
    // Rolls outwards as it climbs, a little more than steam does.
    liquid: true,
    spread: 40,
    windborne: true,
    glow: false,
    // Only warm, in hundredths of a cell a tick: well under fire and steam.
    draft: 15,
    // Stains the air it sits in, so the updraft over a plume, and any gust
    // that carries it off, shows as a smoky haze rather than a dusty one.
    tint: true,
    // Warm, and cooling as it goes: it comes off the fire hot and settles
    // towards this, so a plume carries a little heat up with it.
    temperature: 150,
    hold: 32,
});

// Fire climbs, so fuel nearly always feels it from underneath. Fuel with fire
// below it sometimes chars into smoke instead of catching. The smoke rule is
// tried first and is half as likely as catching, so a bit over a third of a
// tree goes up as smoke and the rest as flame, which is still plenty to carry
// the fire through it. The rule wood.js already has for fire on any side has
// to be registered again after this one, with the same chances, so that the
// narrower rule is tried first.
const fuels = [
    { name: "Wood", chance: 12 },
    { name: "Leaves", chance: 3 },
];
for (const fuel of fuels) {
    sandy.rule({ actor: fuel.name, trigger: "Fire", product: smoke, look: "below", chance: fuel.chance * 2 });
    sandy.rule({ actor: fuel.name, trigger: "Fire", product: "Fire", look: "around", chance: fuel.chance });

    // Lava pressed right against it scorches it to smoke. Lava a diagonal
    // away sets it alight, as it did before.
    sandy.rule({ actor: fuel.name, trigger: "Lava", product: smoke, look: "ortho", chance: fuel.chance });
    sandy.rule({ actor: fuel.name, trigger: "Lava", product: "Fire", look: "around", chance: fuel.chance });
}

// Thins away into the air, slowly: about twice as long as steam lasts.
sandy.rule({ actor: smoke, trigger: "Empty", product: "Empty", look: "around", chance: 600 });
