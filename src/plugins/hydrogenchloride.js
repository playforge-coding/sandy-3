// Hydrogen chloride: the gas that comes off where the two acids meet.
//
// Hydrochloric acid is this gas dissolved in water, and only stays dissolved
// because of the water. Sulfuric acid takes that water for itself, so where
// the two touch the gas has nowhere left to be and boils out of the
// hydrochloric acid. It is the usual way to make the gas in a lab. Coming
// from underneath, since the sulfuric acid sinks, it bubbles up through the
// hydrochloric acid and out of the top.
//
// It is heavier than air, about a quarter again, so unlike steam and smoke it
// sinks. Only slowly, since it is so little heavier: it settles out of the
// sky like a fog, drifts on any breeze while it does, then creeps about along
// the ground and pools in hollows. The gas itself is clear, but it pulls the
// damp out of the air into a white mist, so that is how it shows.
//
// It dissolves in water about as readily as anything does, and what that
// makes is hydrochloric acid again. In a pond that acid sinks and thins back
// out into the water, so a pond soaks up a cloud that settles on it, but a
// lot of gas over a little water leaves acid behind.

const gas = sandy.material({
    name: "Hydrogen Chloride",
    // A pale haze, a little green, to go with the acid it came from.
    color: [206, 220, 182],
    jitter: 24,
    // Air is 20, so this sinks into it, but slowly; see the movement kernel.
    // Anything mobile, from water up, sinks straight through it.
    density: 25,
    mobile: true,
    passable: true,
    // Spreads along the ground once it has settled.
    liquid: true,
    spread: 40,
    windborne: true,
    glow: false,
    // Stains the air, so the mist it makes drifts off on the wind.
    tint: true,
});

// Hydrochloric acid touching sulfuric acid gives up its gas, and the
// sulfuric acid, having soaked up the water that was holding the gas, is
// weakened, slowly, until it is spent.
sandy.rule({ actor: "Hydrochloric Acid", trigger: "Sulfuric Acid", product: gas, look: "ortho", chance: 8 });
sandy.rule({ actor: "Sulfuric Acid", trigger: "Hydrochloric Acid", product: "Empty", look: "ortho", chance: 30 });

// Water soaks it up and becomes acid.
sandy.rule({ actor: "Water", trigger: gas, product: "Hydrochloric Acid", look: "around", chance: 20 });
sandy.rule({ actor: gas, trigger: "Water", product: "Empty", look: "around", chance: 20 });

// Thins away into the air, slowly: well over twice as long as smoke lasts,
// so a cloud of it has time to settle and pool before it is gone.
sandy.rule({ actor: gas, trigger: "Empty", product: "Empty", look: "around", chance: 1500 });
