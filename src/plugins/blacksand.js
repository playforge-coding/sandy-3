// Black sand: what lava becomes where water quenches it.
//
// Lava that meets water does not set into a slab. The water flashes to
// steam and the surface it touched shatters into glassy grit, which is the
// black sand of a volcanic beach where a flow runs into the sea. So this
// retunes the built-in quench, which turned the lava to stone, to leave
// loose black sand instead. Where a flow enters water the sand sinks and
// heaps up on the bottom, and a pool caught in the rain grows a skin of it
// that lies on the surface, as dense as the lava under it, and seals the
// molten rock from the water above. Stone would have done the same job on a
// pool, but stone never moves, so where the lava was the one arriving it
// made rafts at the waterline for the flow to spread out on and pebbles that
// hung in the sea. Hydrochloric acid is mostly water and does the same.
// Sulfuric acid is not, and leaves the stone crust it always did.

sandy.material({
    name: "Black Sand",
    color: [46, 42, 44],
    jitter: 24,
    // Basalt glass: as heavy as sand, so it sinks through water and lies on
    // lava as sand does.
    density: 180,
    mobile: true,
    passable: true,
    liquid: false,
    windborne: true,
    // Conducts as sand does. It comes away from the quench at the lava's
    // temperature, so fresh black sand keeps the water round it boiling for
    // a moment until it has cooled.
    conduct: 48,
});

// Replaces the rule in lava.rs and the one in hydrochloric.js, which each
// turned the lava to stone; the water and the acid still boil off, in
// steam.js.
for (const wet of ["Water", "Hydrochloric Acid"]) {
    sandy.rule({ actor: "Lava", trigger: wet, product: "Black Sand", look: "ortho", chance: 1 });
}
