// Ice and snow, and what salt does to them.
//
// Water freezes below 0°C into ice, a solid that stays where it set, so a
// pond under the Frost tool skins over from the top and a stream poured
// through cold air hangs as icicles. Warmed back past 0°C it melts.
//
// Melting real ice takes as much heat as warming the water it makes by
// eighty degrees, which is why an ice cube sits at 0°C in a warm drink for
// minutes rather than warming straight through. Nothing in the game holds
// heat like that on its own, so ice that has warmed past 0°C becomes thawing
// ice, a second material that looks the same and never shows in the picker.
// It pulls itself back to 0°C every tick, soaking up the heat that comes in,
// and only lets go and becomes water now and then while it is being pushed
// above that. So a block melts from the outside in, slowly in warm air,
// quicker in warm water, and in a moment against lava. Chilled again, it is
// plain ice.
//
// Snow is ice as a powder: light enough to float on water, and blown about
// by the wind. It is a good insulator, and it thaws the same way, through a
// hidden wet snow held at 0°C, so a drift melts from the top down. A deep
// drift slowly packs into ice under its own weight.
//
// Salt melts ice, which is why it goes on roads. Dissolving into the ice
// takes heat, so the salt water it makes is far colder than the ice was,
// down to -21°C, the coldest salt water can be and still be liquid. That is
// the freezing mixture an ice cream maker uses: a pail of ice and salt
// freezes the cream in the middle. Here it is a third hidden material, the
// cold salt water fresh off the ice, which starts at -21°C and becomes
// ordinary salt water a tick later, keeping the cold. Below -21°C salt
// cannot melt ice. Salt water itself only freezes below that, and the ice
// it makes is fresh, since the salt drains out of sea ice as it forms.

const ice = sandy.material({
    name: "Ice",
    // Pale blue and a little glassy.
    color: [196, 228, 246],
    jitter: 14,
    density: 255,
    mobile: false,
    passable: false,
    // Painted at the melting point, and frozen water starts there too, so
    // freezing gives a little heat back rather than taking it away.
    temperature: 0,
    // Conducts about four times as well as water.
    conduct: 200,
});

const thawing = sandy.material({
    name: "Thawing Ice",
    color: [196, 228, 246],
    jitter: 14,
    density: 255,
    mobile: false,
    passable: false,
    hidden: true,
    // Held at the melting point, firmly enough that warm air hardly moves it
    // but lava pushes it well past.
    temperature: 0,
    hold: 32,
    conduct: 200,
});

// Snow and wet snow: the same pair again as a powder, light enough to
// float on water, and blown about by the wind.
const snowLike = {
    color: [244, 248, 252],
    jitter: 10,
    // Mostly air, so it floats on water, but heavy enough to fall through
    // the sky at the usual rate.
    density: 60,
    mobile: true,
    passable: true,
    liquid: false,
    windborne: true,
    // A good insulator, nearly as poor a conductor as wood.
    conduct: 24,
};
const snow = sandy.material({ ...snowLike, name: "Snow", temperature: -5 });
const wet = sandy.material({ ...snowLike, name: "Wet Snow", hidden: true, temperature: 0, hold: 32 });

const cold = sandy.material({
    name: "Cold Salt Water",
    // Salt water's own colour and movement, for the one tick it lasts.
    color: [52, 116, 184],
    jitter: 16,
    density: 136,
    mobile: true,
    passable: true,
    liquid: true,
    spread: 248,
    hidden: true,
    temperature: -21,
    conduct: 160,
});

// Water freezes below 0°C. A cell at a time, a little at random, so a pond
// skins over rather than turning in one tick.
sandy.rule({ actor: "Water", below: 0, product: ice, chance: 8 });

// Salt water only freezes past the coldest salt water can get, and leaves
// its salt behind in the water it drains into, which is not modelled here.
sandy.rule({ actor: "Salt Water", below: -21, product: ice, chance: 8 });

// Salt melts ice and snow into salt water at -21°C, so long as they are not
// already colder than that. These go first so that they win over melting.
for (const frozen of [ice, thawing, snow, wet]) {
    sandy.rule({ actor: frozen, trigger: "Salt", above: -21, product: cold, look: "around", chance: 4 });
    sandy.rule({ actor: "Salt", trigger: frozen, above: -21, product: "Empty", look: "around", chance: 10 });
}
// Fresh off the ice, it is salt water like any other, at whatever
// temperature it is. Any temperature at all fires this; the range is only
// there because a rule needs a trigger or one.
sandy.rule({ actor: cold, below: 3000, product: "Salt Water", chance: 1 });

// Each warmed past 0°C starts to thaw, and chilled again freezes back.
// Thawing, it melts while heat keeps pushing it above 0°C: in a few ticks
// when something much hotter is against it, and otherwise slowly, and only
// where it is open to the air or wet, so a block or a drift melts from the
// outside in rather than all through at once. Its hold keeps it at 0°C when
// nothing is warming it. Snow is finer, so it goes a little quicker.
const pairs = [
    { solid: ice, melting: thawing, chance: 240 },
    { solid: snow, melting: wet, chance: 120 },
];
for (const { solid, melting, chance } of pairs) {
    sandy.rule({ actor: solid, above: 0, product: melting, chance: 1 });
    sandy.rule({ actor: melting, below: 0, product: solid, chance: 1 });
    sandy.rule({ actor: melting, above: 30, product: "Water", chance: 4 });
    for (const open of ["Empty", "Water", "Salt Water", "Steam"]) {
        sandy.rule({ actor: melting, trigger: open, above: 0, product: "Water", look: "around", chance });
    }
}

// Snow with snow lying on it slowly packs into ice.
sandy.rule({ actor: snow, trigger: snow, product: ice, look: "above", chance: 3000 });
