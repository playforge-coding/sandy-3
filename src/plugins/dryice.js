// Dry ice, and the carbon dioxide it turns into.
//
// Dry ice is frozen carbon dioxide. At ordinary pressure it never melts:
// it goes straight from solid to gas at -78°C, and while it is doing that it
// stays at -78°C, however warm its surroundings. So it is the cold opposite
// of lava, a lump that chills whatever is against it. Water poured over it
// freezes, and a pellet dropped in a pond grows a shell of ice.
//
// It is not pinned quite as hard as lava, so enough heat does push it past
// its point: under the torch, or against a flame or lava, it boils off in a
// rush. In the open air it goes slowly, from the surface in, and in water a
// good deal faster, which is the fog machine trick.
//
// The gas is half again as heavy as air, so like hydrogen chloride it sinks,
// slowly, and pools along the ground and in hollows. It comes off as cold as
// the dry ice was and warms up as the air does. The gas is clear, but the
// cold of it fogs the damp out of the air, so it shows as a white mist. It
// smothers fire: a flame it reaches goes out, so a cloud of it rolling
// downhill puts out whatever is burning in the valley.

const dryice = sandy.material({
    name: "Dry Ice",
    color: [232, 238, 242],
    jitter: 12,
    // Pellets, about one and a half times as heavy as water: they sink in a
    // pond and in hydrochloric acid, and lie on sulfuric acid.
    density: 160,
    mobile: true,
    passable: true,
    liquid: false,
    windborne: false,
    // Held hard at -78°C: what the hold cannot take away is what makes it
    // boil off, below.
    temperature: -78,
    hold: 192,
    conduct: 64,
});

const gas = sandy.material({
    name: "Carbon Dioxide",
    color: [228, 234, 238],
    jitter: 20,
    // Air is 20 and hydrogen chloride, a quarter heavier than air, is 25.
    // This is half again as heavy, so it sinks a little faster.
    density: 30,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 40,
    windborne: true,
    tint: true,
    // A poor conductor that drifts back to the air's temperature as the air
    // does, so a cold cloud warms off rather than freezing what it passes.
    hold: 4,
    conduct: 16,
});

// Pushed much above -78°C, by the torch or a flame or lava beside it, it
// boils off fast.
sandy.rule({ actor: dryice, above: -70, product: gas, chance: 4 });

// Otherwise from the surface: quickly in water, slowly in the air.
sandy.rule({ actor: dryice, trigger: "Water", product: gas, look: "around", chance: 30 });
sandy.rule({ actor: dryice, trigger: "Empty", product: gas, look: "around", chance: 200 });

// It puts out a flame it touches.
for (const flame of ["Fire", "Sodium Flame"]) {
    sandy.rule({ actor: flame, trigger: gas, product: "Empty", look: "around", chance: 1 });
}

// Thins away into the air, slowly, the way hydrogen chloride does, so a
// cloud of it has time to settle before it is gone.
sandy.rule({ actor: gas, trigger: "Empty", product: "Empty", look: "around", chance: 1500 });
