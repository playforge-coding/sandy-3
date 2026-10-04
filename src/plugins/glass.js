// Glass: sand melted down, and what it sets into.
//
// Pure sand is quartz, which melts at about 1700°C, hotter than lava, so
// sand on its own only melts under the torch. Glassmakers have always mixed
// in something with sodium in it to bring that down, and sodium sulfate, the
// salt cake left over from making hydrogen chloride, was the one the old
// works used. Here sand mixed with sodium sulfate or salt melts at 900°C,
// which a lava pool or a long spell under the torch will get it to. Salt
// stands in for the soda ash real glassmakers made from it.
//
// Molten glass is very thick, far thicker than lava, and glows. It sets as
// it cools: below 600°C it is solid glass, so a pour of it sets from the
// outside in, and dropped in water it sets at once while the water boils.
// Glass heated back past 900°C melts again.

const molten = sandy.material({
    name: "Molten Glass",
    color: [255, 168, 72],
    jitter: 18,
    // Glass is about as heavy as sand, a shade lighter, so sand sinks
    // through a pool of it and it floats on lava.
    density: 176,
    mobile: true,
    passable: true,
    liquid: true,
    // Hot glass is something like a hundred times thicker than lava.
    spread: 3,
    windborne: false,
    glow: true,
    // Painted at its melting point, and sand that melts starts there, so
    // melting takes up heat rather than giving it.
    temperature: 900,
    conduct: 48,
});

const glass = sandy.material({
    name: "Glass",
    // Pale and clear, a little green at the edges as window glass is.
    color: [200, 226, 222],
    jitter: 12,
    density: 255,
    mobile: false,
    passable: false,
    conduct: 48,
});

// Sand with sodium beside it melts at 900°C, and the sodium goes into the
// melt with it.
for (const flux of ["Salt", "Sodium Sulfate"]) {
    sandy.rule({ actor: "Sand", trigger: flux, above: 900, product: molten, look: "around", chance: 4 });
    sandy.rule({ actor: flux, trigger: "Sand", above: 900, product: molten, look: "around", chance: 4 });
}

// Sand on its own only at 1700°C.
sandy.rule({ actor: "Sand", above: 1700, product: molten, chance: 4 });

// It sets below 600°C, and melts again above 900°C.
sandy.rule({ actor: molten, below: 600, product: glass, chance: 4 });
sandy.rule({ actor: glass, above: 900, product: molten, chance: 8 });
