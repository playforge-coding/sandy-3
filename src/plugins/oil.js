// Oil: a dark liquid that floats on water and burns.
//
// It is lighter than water and does not mix with it, so a spill spreads out
// over a pond in a film. It is about ten times as thick as water, so it runs
// a little slower. It catches from a flame or lava, or on its own once it is
// hot enough, at around 260°C, and burns with a lot of black smoke.
//
// Only the surface of a pool burns, since the oil needs air to burn in. A
// flame is a gas and would float straight off a liquid, so burning oil is a
// material of its own, kept out of the picker: oil that stays in the pool,
// hot, and gives off flames and smoke from the top until it is used up.
//
// A fire runs across a pool because the oil next to a flame warms enough to
// give off vapour, and the vapour catches. That takes a second hidden
// material, warm oil, which looks just like oil. Oil beside burning oil
// becomes warm oil, and warm oil open to the air catches, while warm oil
// under the surface, with no air to burn in, settles back to plain oil after
// a moment. So the fire spreads along the top and eats down only as fast as
// the oil above burns away. Smothered, with no air left against it, burning
// oil goes out.
//
// Water poured on does not put an oil fire out. It is heavier, so it sinks
// straight through to the bottom, where the fire cannot reach it. Carbon
// dioxide, which lies on top, smothers it.

const looks = {
    color: [44, 34, 26],
    jitter: 10,
    // Lighter than water, so it floats on it, and on everything heavier.
    density: 112,
    mobile: true,
    passable: true,
    liquid: true,
    // About ten times as thick as water: one halving down from water's 255.
    spread: 128,
    windborne: false,
    // A poor conductor, a little better than wood.
    conduct: 24,
};
const oil = sandy.material({ ...looks, name: "Oil" });
// Warm oil starts at about its fire point, so oil that has just gone out
// comes away at that rather than as hot as it was burning, and the heat of a
// fire leaves with the flames rather than building up in the pool.
const warm = sandy.material({ ...looks, name: "Warm Oil", hidden: true, temperature: 60 });

const burning = sandy.material({
    ...looks,
    name: "Burning Oil",
    color: [236, 112, 32],
    jitter: 60,
    glow: true,
    hidden: true,
    // Held hot while it burns, but not pinned, so the Frost tool can cool it
    // until it goes out.
    temperature: 400,
    hold: 16,
});

// Burning oil gives off smoke from the top, burns away into flame where it
// meets the air, and goes out where it no longer does. Carbon dioxide over
// it puts it out sooner, and so does water right under it: the last thin
// film on a pond is cooled by the water below its fire point and is left
// unburnt. Cooled below 150°C, well under its fire point, it goes out and
// is plain oil again, not warm oil, which would catch straight away. The
// rules are tried in this order, so the last one only fires on a cell that
// the others have passed over.
sandy.rule({ actor: burning, below: 150, product: oil });
sandy.rule({ actor: burning, trigger: "Carbon Dioxide", product: warm, look: "around", chance: 1 });
sandy.rule({ actor: burning, trigger: "Water", product: warm, look: "below", chance: 10 });
sandy.rule({ actor: burning, trigger: "Empty", product: "Smoke", look: "above", chance: 300 });
sandy.rule({ actor: burning, trigger: "Empty", product: "Fire", look: "around", chance: 150 });
sandy.rule({ actor: burning, below: 3000, product: warm, chance: 120 });

// Warm oil catches where it is open to the air, unless carbon dioxide is
// keeping the air off or water under it is keeping it cool, and settles back
// to oil where it is not.
sandy.rule({ actor: warm, trigger: "Carbon Dioxide", product: oil, look: "around", chance: 1 });
sandy.rule({ actor: warm, trigger: "Water", product: oil, look: "below", chance: 1 });
sandy.rule({ actor: warm, trigger: "Empty", product: burning, look: "around", chance: 2 });
sandy.rule({ actor: warm, below: 3000, product: oil, chance: 20 });

// Oil next to burning oil warms. Either catches from a flame or lava against
// it, and oil catches on its own once it is hot enough, at about 260°C,
// where it is open to the air.
sandy.rule({ actor: oil, trigger: burning, product: warm, look: "around", chance: 6 });
for (const fuel of [oil, warm]) {
    for (const hot of ["Fire", "Lava", "Sodium Flame"]) {
        sandy.rule({ actor: fuel, trigger: hot, product: burning, look: "around", chance: 3 });
    }
}
sandy.rule({ actor: oil, trigger: "Empty", above: 260, product: burning, look: "around", chance: 2 });
